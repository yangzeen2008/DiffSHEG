"""Unexecuted real-backend wiring, closed at the first public run statement.

Only standard-library/CPU-preparation imports at module scope. No CLI, owner
token issuer, queue or automatic retry. All stage bodies below are dormant;
they are implementation, not evidence of real restoration or quality.
"""
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import types
import zipfile

from utils import c010_auxiliary_bundle_prepare_v1 as C

LIVE_BACKEND_ENABLED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_bound(binding):
    p = Path(binding['path'])
    require(p.stat().st_size == binding['bytes'] and file_hash(p) == binding['sha256'], 'Bound file changed: '+str(p))
    return p


def array_hash(value):
    a = value.detach().cpu().contiguous().numpy() if hasattr(value, 'detach') else value
    return hashlib.sha256(C.digest(dict(shape=list(a.shape), dtype=a.dtype.str)).encode()+a.tobytes()).hexdigest()


class RealBackend:
    """Dedicated fresh worker only; future admission machinery is not issued here."""

    def __init__(self, spec=None):
        self.spec = copy.deepcopy(spec)
        self.phase = 'CLOSED'
        self.trainer = self.dataset = self.child = None
        self.training_hook = None
        self.last_clean_checkpoint = None
        self.recovery_points = {}
        self.optimizer_step_in_flight = False
        self.out = None
        self.used = False
        self.restore_anchor = None
        self.model_calls = self.update_attempts = self.completed_updates = 0
        self.training_model_calls = self.generation_model_calls = 0

    def describe(self):
        return dict(status='REAL_BACKEND_CODE_ONLY_NOT_RUN', execution_enabled=False,
                    training_authorized=False, real_state_verified=False, real_data_verified=False,
                    quality_admission='NOT_EVALUATED', queue=[], automatic_retry=False)

    def _admission(self, permit):
        # Permanent default close: no environment variable, CLI flag or copied
        # historical authorization can turn the present implementation on.
        require(LIVE_BACKEND_ENABLED, 'REAL_BACKEND_DISABLED_PENDING_NEW_ADMISSION')
        require(type(permit) is dict and permit.get('explicit_current_plan_start') is True,
                'Future owner must bind a new explicit start, never historical authorization')
        require(type(self.spec) is dict and self.spec.get('training_authorized') is True,
                'Current preparation spec is not execution admission')
        require(permit.get('spec_sha256') == C.digest(self.spec), 'Owner/plan identity')
        require(permit.get('pid') == os.getpid() and permit.get('single_attempt') is True, 'Process-bound single attempt')
        budget = self.spec.get('owner_budget')
        require(type(budget) is dict and all(type(budget.get(k)) in (int, float) and math.isfinite(budget[k]) and budget[k] > 0
                    for k in ('total_seconds', 'train_seconds_per_arm', 'generation_seconds', 'score_seconds',
                              'host_rss_bytes', 'cuda_allocated_bytes', 'cuda_reserved_bytes')),
                'Numerical owner limits required; historical cost is not a limit')

    def _event(self, event, **fields):
        row = dict(event=event, phase=self.phase, elapsed_seconds=time.monotonic()-self.started,
                   model_calls=self.model_calls, update_attempts=self.update_attempts,
                   completed_updates=self.completed_updates, training_model_calls=self.training_model_calls,
                   generation_model_calls=self.generation_model_calls, **fields)
        with (self.out/'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())

    def _save_json(self, relative, value):
        path = self.out/relative
        require(path.resolve().is_relative_to(self.out), 'Output path boundary')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)

    def _check(self):
        import psutil
        b = self.spec['owner_budget']
        require(not (self.out/'STOP_REQUESTED').exists(), 'Owner stop requested')
        require(time.monotonic()-self.started < b['total_seconds'], 'Owner total deadline')
        if hasattr(self, 'stage_deadline'):
            require(time.monotonic() < self.stage_deadline, 'Owner stage deadline')
        rss = psutil.Process().memory_info().rss
        if self.child is not None and self.child.poll() is None:
            try:
                rss += psutil.Process(self.child.pid).memory_info().rss
            except psutil.NoSuchProcess:
                require(self.child.poll() is not None, 'Scorer child identity disappeared')
        require(rss <= b['host_rss_bytes'], 'Owner combined worker/scorer RSS cap')
        if self.torch.cuda.is_initialized():
            require(self.torch.cuda.max_memory_allocated(self.device) <= b['cuda_allocated_bytes']
                    and self.torch.cuda.max_memory_reserved(self.device) <= b['cuda_reserved_bytes'], 'Owner CUDA cap')

    def _phase(self, name, seconds=None):
        self.phase = name
        self.stage_deadline = self.started+self.spec['owner_budget']['total_seconds'] if seconds is None else time.monotonic()+seconds
        self._check(); self._event('phase_start')

    def _seed(self, seed):
        random.seed(seed); self.np.random.seed(seed)
        self.torch.default_generator.manual_seed(seed)
        # Same CPU/active-device stream as the original schedule, without
        # reseeding unrelated visible devices in this dedicated worker.
        with self.torch.cuda.device(self.device): self.torch.cuda.manual_seed(seed)

    def _rng(self):
        return dict(python=random.getstate(), numpy=self.np.random.get_state(), cpu=self.torch.get_rng_state(),
                    cuda=self.torch.cuda.get_rng_state(self.device))

    def _restore_rng(self, state):
        random.setstate(state['python']); self.np.random.set_state(state['numpy'])
        self.torch.set_rng_state(state['cpu']); self.torch.cuda.set_rng_state(state['cuda'], self.device)

    def _rng_hash(self):
        # Original model serializer does not encode NumPy arrays in full;
        # RNG evidence must include every NumPy state byte, not truncated repr.
        def encode(value):
            if self.torch.is_tensor(value) or isinstance(value, self.np.ndarray):
                return dict(array_sha256=array_hash(value))
            if isinstance(value, dict):
                return {k:encode(v) for k,v in sorted(value.items())}
            if isinstance(value, (tuple,list)):
                return [encode(v) for v in value]
            return value
        return C.digest(encode(self._rng()))

    def _install_archive(self):
        require(not any(k.split('.')[0] in ('models', 'trainers', 'datasets') for k in sys.modules), 'Fresh neural worker namespace')
        protocol = json.loads(read_bound(self.spec['original_protocol']).read_text('utf-8'))
        archive = read_bound(self.spec['source_archive'])
        dest = self.out/'bound_sources'; dest.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name, sha in protocol['source_hashes'].items():
                if not name.startswith(('models/', 'trainers/', 'datasets/', 'utils/', 'options/')) or not name.endswith('.py'):
                    continue
                rel = Path(name)
                require(not rel.is_absolute() and '..' not in rel.parts, 'Archived path boundary')
                raw = z.read(name)
                require(hashlib.sha256(raw).hexdigest() == sha, 'Original source SHA: '+name)
                target = dest/rel; target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream: stream.write(raw)
        # Keep already-loaded preparation modules as isolated scheduling helpers;
        # every subsequently imported production utils leaf resolves to the archive.
        allowed = {'utils', 'utils.c010_auxiliary_bundle_prepare_v1', __name__}
        require(all(k in allowed for k in sys.modules if k == 'utils' or k.startswith('utils.')), 'No stale production utils modules')
        self.old_utils_path = list(sys.modules['utils'].__path__)
        sys.modules['utils'].__path__ = [str(dest/'utils')]
        self.archive_path = str(dest); sys.path.insert(0, self.archive_path)
        self.Model = importlib.import_module('models.transformer').UniDiffuser
        self.Trainer = importlib.import_module('trainers.ddpm_beat_trainer').DDPMTrainer_beat
        self.Dataset = importlib.import_module('datasets.beat').BeatDataset
        safety = importlib.import_module('utils.training_safety')
        self.accumulation = safety.accumulation_batch_plan
        safety.validate_accumulation_checkpoint(self.cfg, 2)
        # Use the EXACT original state serializer, not a similar new digest.
        with zipfile.ZipFile(archive) as z: raw = z.read('assets/run_v5_late_lr_pair.py')
        require(hashlib.sha256(raw).hexdigest() == protocol['source_hashes']['assets/run_v5_late_lr_pair.py'], 'Original serializer binding')
        import ast
        fn = next(n for n in ast.parse(raw.decode('utf-8')).body if isinstance(n, ast.FunctionDef) and n.name == 'nested_hash')
        ns = dict(torch=self.torch, hashlib=hashlib)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), 'original_nested_hash', 'exec'), ns)
        self.nested_hash = ns['nested_hash']
        self.protocol = protocol

    def _options(self, arm):
        cfg = copy.deepcopy(self.cfg)
        cfg.update(mode='test', device=self.device, lr=2e-5, reset_lr=True, resume=True,
                   new_cache=False, rebuild_motion_cache=False, workers=0, num_epochs=15,
                   name='c010_auxiliary_bundle_'+arm, save_root=str(self.out/arm),
                   model_dir=str(self.out/arm/'model'), meta_dir=str(self.out/arm/'meta'))
        for split in ('train', 'val', 'test'):
            cfg[split+'_data_path'] = str(Path(self.spec['cache_root'])/split)+os.sep
        cfg['mean_pose_path'] = cfg['train_data_path']
        cfg['c010_auxiliary_bundle_arm'] = arm
        cfg['c010_backward_terms'] = list(C.SELECTED_TERMS if arm=='B_four' else C.ORIGINAL_TERMS)
        return types.SimpleNamespace(**cfg)

    def _new_trainer(self, arm):
        o = self._options(arm)
        model = self.Model(opt=o, input_feats=o.net_dim_pose, audio_dim=o.audio_dim,
                           aud_latent_dim=o.audio_latent_dim, style_dim=o.style_dim, num_frames=o.n_poses,
                           num_layers=o.num_layers, latent_dim=o.latent_dim, no_clip=o.no_clip, no_eff=o.no_eff, pe_type=o.PE)
        return self.Trainer(o, model, eval_model=None)

    def _restore_parent(self, arm):
        self._check(); self._seed(1234)
        t = self._new_trainer(arm); self.trainer = t
        state = self.torch.load(str(read_bound(self.spec['parent'])), map_location='cpu', mmap=True)
        require(state['ep'] == 9 and state['total_it'] == 3010, 'Exact E9 parent')
        t.encoder.load_state_dict(state['encoder'], strict=True)
        require(all(p.requires_grad and p.dtype == self.torch.float32 for p in t.encoder.parameters()), 'Original full FP32 trainable scope')
        t.opt_encoder = self.torch.optim.Adam(t.encoder.parameters(), lr=self.cfg['lr'])
        t.opt_encoder.load_state_dict(state['opt_encoder'])
        require(self.nested_hash(t.encoder.state_dict()) == self.protocol['parent_model_sha256']
                and self.nested_hash(t.opt_encoder.state_dict()) == self.protocol['parent_adam_sha256'], 'Actual parent model/Adam mismatch')
        require({int(v['step']) for v in t.opt_encoder.state.values()} == {1510}, 'Original Adam1510')
        for group in t.opt_encoder.param_groups: group['lr'] = 2e-5
        require(self.nested_hash(t.opt_encoder.state_dict()['state']) == self.protocol['parent_adam_state_sha256'], 'Moments changed with LR')
        actual_ids = [id(p) for group in t.opt_encoder.param_groups for p in group['params']]
        require(actual_ids == [id(p) for p in t.encoder.parameters()], 'Optimizer original parameter ordering')
        t.axis_angle_mean = self.torch.as_tensor(self.dataset.mean_pose_axis_angle, device=self.device, dtype=self.torch.float32)
        t.axis_angle_std = self.torch.as_tensor(self.np.maximum(self.dataset.std_pose_axis_angle, .01), device=self.device, dtype=self.torch.float32)
        t.opt.mode = 'train'; t.train_mode(); t.zero_grad([t.opt_encoder])
        original = t.backward_G
        def selected_loss(instance):
            logs = original()
            original_total = instance.final_loss
            chosen = C.select_backward_scalar(instance.loss_terms, original_total, arm)
            instance.final_loss = chosen
            logs.update(original_final_loss=float(original_total.detach()), final_loss=float(chosen.detach()))
            return logs
        # Only this instance changes; original forward/update/clip/step bodies remain intact.
        t.backward_G = types.MethodType(selected_loss, t)
        def training_forward(module,args):
            self.model_calls += 1; self.training_model_calls += 1; self._check()
        self.training_hook = t.encoder.register_forward_pre_hook(training_forward)
        names = [(n, list(p.shape), str(p.dtype)) for n,p in t.encoder.named_parameters()]
        receipt = dict(arm=arm, model=self.nested_hash(t.encoder.state_dict()),
                       parent_adam=self.protocol['parent_adam_sha256'], trainable_layout=C.digest(names),
                       rng_after_restore=self._rng_hash())
        self._save_json(arm+'/parent_restoration.json', receipt)
        del state
        return receipt

    def _clean_checkpoint(self, arm, epoch, updates):
        t = self.trainer
        require(not self.optimizer_step_in_flight and all(p.grad is None or not self.torch.any(p.grad) for p in t.encoder.parameters()),
                'Checkpoint only after complete accumulation/zero_grad')
        target = self.out/arm/'model'/('e%03d.tar'%epoch); target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), 'Immutable clean recovery checkpoint')
        tmp = target.with_suffix('.partial')
        t.save(str(tmp), epoch, 3010+(epoch-9)*301, None, None, None, 99999, 99999, 0)
        os.replace(tmp, target)
        rng_file = target.with_suffix('.rng')
        with rng_file.open('xb') as stream:
            self.torch.save(dict(rng=self._rng(), arm=arm, epoch=epoch, next_epoch=epoch+1,
                                 additional_updates=updates, zero_accumulation=True,
                                 parent_sha256=self.spec['parent']['sha256'], spec_sha256=C.digest(self.spec)), stream)
        self.last_clean_checkpoint = dict(path=str(target), bytes=target.stat().st_size, sha256=file_hash(target),
                                          rng_path=str(rng_file), rng_sha256=file_hash(rng_file), arm=arm,
                                          additional_updates=updates, model_sha256=self.nested_hash(t.encoder.state_dict()))
        self.recovery_points[arm] = copy.deepcopy(self.last_clean_checkpoint)
        self._event('clean_recovery_point', checkpoint=self.last_clean_checkpoint)
        return copy.deepcopy(self.last_clean_checkpoint)

    def _train_arm(self, arm, orders):
        self._phase('TRAIN_'+arm, self.spec['owner_budget']['train_seconds_per_arm'])
        self.last_clean_checkpoint = None
        restored = self._restore_parent(arm)
        training_calls_before = self.training_model_calls
        if self.restore_anchor is None:
            self.restore_anchor = copy.deepcopy(restored)
        else:
            require(all(self.restore_anchor[k] == restored[k] for k in ('model','parent_adam','trainable_layout','rng_after_restore')),
                    'Actual paired restoration mismatch BEFORE second arm update')
        updates = 0
        for epoch in range(10, 15):
            t = self.trainer; t.epoch = epoch; t.train_mode(); t.zero_grad([t.opt_encoder])
            # Explicit rows, no loader worker lifetime/prefetch RNG to confound arms.
            for i in range(301):
                self._check()
                positions = orders[epoch-10][i*128:(i+1)*128].tolist()
                batch = self.torch.utils.data.default_collate([self.dataset[j] for j in positions])
                self._seed(720925+epoch*1000+i)
                motion = self.torch.cat((batch['pose_axis_angle'],batch['facial']),-1)
                t.in_sem = batch['sem'].to(self.device)
                t.forward([batch['aud_feat'],motion,t.one_hot(batch['id'],t.opt.speaker_dim)],
                          add_cond={'pretrain_aud_feat':batch['pretrain_aud_feat'].to(self.device)}, inpaint_dict={})
                div, step = self.accumulation(i,38468,128,2,len(positions))
                self.optimizer_step_in_flight = bool(step)
                self.update_attempts += int(step)
                self._event('microbatch_update_attempt', arm=arm, epoch=epoch, microbatch=i, optimizer_step=bool(step))
                losses = t.update(loss_divisor=div,step_optimizer=step)
                self.torch.cuda.synchronize(self.device)
                self.optimizer_step_in_flight = False
                updates += int(step); self.completed_updates += int(step)
                self._event('microbatch_complete', arm=arm, epoch=epoch, microbatch=i, losses=losses,
                            RNG_state_sha256=self._rng_hash())
                self._check()
            self._clean_checkpoint(arm,epoch,updates)
        require(updates == 755 and {int(v['step']) for v in self.trainer.opt_encoder.state.values()} == {2265}, 'Exact fixed755 updates')
        require(self.training_model_calls-training_calls_before == 1505, 'Exact original one field per microbatch')
        endpoint = copy.deepcopy(self.last_clean_checkpoint)
        self._release_trainer()
        return restored, endpoint

    def _release_trainer(self):
        if self.training_hook is not None:
            self.training_hook.remove(); self.training_hook = None
        if self.trainer is not None:
            self.trainer.zero_grad([self.trainer.opt_encoder]) if hasattr(self.trainer,'opt_encoder') else None
            # Remove the instance closure's bound-method cycle before GC/free.
            if 'backward_G' in vars(self.trainer): delattr(self.trainer,'backward_G')
            self.trainer = None
        import gc
        gc.collect()
        if self.torch.cuda.is_initialized(): self.torch.cuda.empty_cache()

    def _generate(self, endpoints):
        from unittest.mock import patch
        self._phase('GENERATE_ALL30', self.spec['owner_budget']['generation_seconds'])
        with self.np.load(read_bound(self.spec['generation_features']), allow_pickle=False) as z:
            package = {k:z[k].copy() for k in z.files}
        selected = {c['id']:C.select_conditions(package,c['id']) for c in C.cases()}; del package
        receipts, captures = [], {}
        for track in C.TRACKS:
            self.trainer = self._new_trainer(track); t = self.trainer
            b = self.spec['parent'] if track == 'E9' else endpoints[track]
            state = self.torch.load(str(read_bound(b)),map_location='cpu',mmap=True)
            t.encoder.load_state_dict(state['encoder'],strict=True); del state
            require(self.nested_hash(t.encoder.state_dict()) == (self.protocol['parent_model_sha256'] if track=='E9' else b['model_sha256']), 'Evaluation endpoint identity')
            t.eval_mode()
            require(t.diffusion.sample_steps == 50 and t.diffusion.use_rk4, 'Original RK4/50 sampler')
            def field_hook(module,args):
                self.model_calls += 1; self.generation_model_calls += 1; self._check()
            handle = t.encoder.register_forward_pre_hook(field_hook)
            try:
                with self.torch.no_grad():
                    for case in C.cases():
                        features = selected[case['id']]; windows=[]; pieces=[]; draws=[]
                        cond_sha = C.digest({k:array_hash(v) for k,v in sorted(features.items())})
                        for wi in range(4):
                            self._check(); self._seed(case['seed']+wi)
                            context = self.torch.zeros((1,34,192), device=self.device)
                            mask = self.torch.zeros_like(context,dtype=self.torch.bool)
                            if wi:
                                context[:,:20] = windows[-1][:,10:30]; mask[:,:20] = True
                            condition = dict(gt=context,outpainting_mask=mask)
                            kwargs = dict(audio_emb=self.torch.from_numpy(features['aud_feat'][wi:wi+1].copy()).to(self.device),
                                length=self.torch.full((1,),34,dtype=self.torch.long,device=self.device),
                                person_id=t.one_hot(self.torch.from_numpy(features['id'][wi:wi+1].copy()),t.opt.speaker_dim).to(self.device),
                                add_cond={'pretrain_aud_feat':self.torch.from_numpy(features['pretrain_aud_feat'][wi:wi+1].copy()).to(self.device)},
                                y=condition,pe_type=t.opt.PE)
                            # Observe original draws without changing their values/order or solver body.
                            window_draws=[]; randn=self.torch.randn; randn_like=self.torch.randn_like
                            def observed(fn):
                                def call(*args,**kw):
                                    value=fn(*args,**kw); window_draws.append(array_hash(value)); return value
                                return call
                            before=self.model_calls
                            with patch.object(self.torch,'randn',observed(randn)), patch.object(self.torch,'randn_like',observed(randn_like)):
                                pred=t.diffusion.sample_with_inpaint(t.encoder,(1,34,192),model_kwargs=kwargs,
                                    inpaint_dict=condition,progress=False,device=self.device)
                            require(len(window_draws)==2 and self.model_calls-before==200, 'Original two noise draws and200 fields')
                            require(pred.dtype==self.torch.float32 and pred.shape==(1,34,192) and self.torch.isfinite(pred).all(), 'Finite generation')
                            require(not wi or self.torch.equal(pred[:,:20],context[:,:20]), 'Own full192 history bridge')
                            windows.append(pred.detach().clone()); pieces.append(pred[:,0 if wi==0 else 20:30])
                            draws.append(window_draws)
                        committed=self.torch.cat(pieces,dim=1)[0].cpu().numpy().copy()
                        relative='captures/'+case['id']+'_'+track+'.npz'; path=self.out/relative; path.parent.mkdir(exist_ok=True)
                        with path.open('xb') as stream:self.np.savez(stream,prediction=committed)
                        row=dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',frames=60,split='val',cache_id=C.VAL_CACHE_ID,
                                 mode='cold_self_history',label_payload_reads=0,conditions_sha256=cond_sha,noise_sha256=C.digest(draws),
                                 committed_sha256=array_hash(committed),file=dict(path=str(path),bytes=path.stat().st_size,sha256=file_hash(path)))
                        receipts.append(row); captures[case['id'],track]=row['file']
                        self._save_json('captures/'+case['id']+'_'+track+'.json',row)
            finally:
                handle.remove(); self._release_trainer(); del t
        require(self.generation_model_calls==24000, 'Exact generation field count, no extra model queries')
        C.check_generation_barrier(receipts)
        self._save_json('generation_complete.json',dict(receipts=receipts,model_calls=self.model_calls,
                         training_model_calls=self.training_model_calls,generation_model_calls=self.generation_model_calls,label_payload_reads=0))
        return receipts,captures

    def _scoring_bundles(self, receipts, captures):
        self._phase('PREPARE_CPU_SCORE_INPUTS')
        registry=json.loads(read_bound(self.spec['source_registry']).read_text('utf-8'))
        sources={}
        for row in registry['sources']:
            source=json.loads(read_bound(row['source_binding']).read_text('utf-8'))
            require(source==row['source'] and row['cache_id']==C.VAL_CACHE_ID, 'All five bound sources before labels')
            sources[row['source_key']]=dict(cache_id=C.VAL_CACHE_ID,source_key=row['source_key'],
                                           source_binding_sha256=row['source_binding_sha256'],source=source)
        require(set(sources)=={c['source_key'] for c in C.cases()}, 'Exact five source keys')
        def labels():
            with self.np.load(read_bound(self.spec['loss_labels']),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
        deferred=C.DeferredScoringLabels(labels,lambda key:copy.deepcopy(sources[key]))
        indexed={(r['case_id'],r['track']):r for r in receipts}; jobs=[]
        for case in C.cases():
            label=deferred.assemble(case['id'],receipts)
            for track in C.TRACKS:
                capture=read_bound(captures[case['id'],track])
                with self.np.load(capture,allow_pickle=False) as z:prediction=z['prediction'].copy()
                receipt=indexed[case['id'],track]
                require(array_hash(prediction)==receipt['committed_sha256'], 'No changed prediction after barrier')
                name=case['id']+'_'+track
                bundle=self.out/'scoring_inputs'/(name+'.npz'); bundle.parent.mkdir(exist_ok=True)
                with bundle.open('xb') as stream:self.np.savez(stream,prediction=prediction,target=label['target'],**label['statistics'])
                metadata=dict(origin='prospective_capture',source=label['source'],conditions_sha256=receipt['conditions_sha256'],noise_sha256=receipt['noise_sha256'])
                self._save_json('scoring_inputs/'+name+'.json',metadata)
                jobs.append(dict(case_id=case['id'],track=track,bundle=dict(path=str(bundle),bytes=bundle.stat().st_size,sha256=file_hash(bundle)),
                                 metadata=dict(path=str(bundle.with_suffix('.json')),bytes=bundle.with_suffix('.json').stat().st_size,sha256=file_hash(bundle.with_suffix('.json')))))
        self._save_json('scoring_jobs.json',dict(jobs=jobs,label_provider_calls=deferred.label_provider_calls))
        return jobs

    def _score_cpu(self, jobs):
        self._phase('CPU_SCORE_ONLY',self.spec['owner_budget']['score_seconds'])
        scorer=read_bound(self.spec['metric_producer'])
        results=[]
        for job in jobs:
            self._check(); name=job['case_id']+'_'+job['track']; dest=self.out/'metrics'/(name+'.json'); dest.parent.mkdir(exist_ok=True)
            command=[sys.executable,'-B','-X','utf8',str(scorer),'--bundle',str(read_bound(job['bundle'])),
                     '--metadata',str(read_bound(job['metadata'])),'--out',str(dest)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
            # Separate CPU interpreter is mandatory: producer rejects neural imports.
            with (dest.with_suffix('.txt')).open('x',encoding='utf-8') as stream:
                self.child=subprocess.Popen(command,cwd=self.spec['workspace'],env=env,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                while self.child.poll() is None:
                    self._check(); time.sleep(.1)
                require(self.child.returncode==0,'CPU metric producer stopped; no retry')
                self.child=None
            packet=json.loads(dest.read_text('utf-8'))
            require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS','Metric-only receipt')
            results.append(dict(case_id=job['case_id'],track=job['track'],path=str(dest),sha256=file_hash(dest)))
        return dict(status='METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION',cases=results,quality_admission='NOT_EVALUATED')

    def run(self, permit=None):
        self._admission(permit)  # Before IO, numerical imports, model construction or any callback.
        require(not self.used, 'Single-use real backend; no automatic retry')
        self.used = True
        self.started=time.monotonic()
        self.out=Path(self.spec['output']).resolve()
        require(self.out.parent==Path(self.spec['workspace']).resolve()/'logs' and not self.out.exists(),'Exclusive local run directory')
        self.out.mkdir()
        import numpy as np
        import torch
        self.np,self.torch=np,torch; self.device=torch.device('cuda:0')
        host=None; host_flags=None
        try:
            require(torch.cuda.is_available(),'Declared CUDA device unavailable')
            require(torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled(), 'Fresh FP32 worker without autocast')
            host=self._rng()
            host_flags=dict(threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
                            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),benchmark=torch.backends.cudnn.benchmark,
                            cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                            cudnn_tf32=torch.backends.cudnn.allow_tf32)
            torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
            self.cfg=json.loads(read_bound(self.spec['original_config']).read_text('utf-8'))
            require((self.cfg['batch_size'],self.cfg['grad_accum_steps'],self.cfg['n_poses'],self.cfg['dim_pose'])==(128,2,34,141), 'Original fixed shape/batch')
            require(self.cfg['fm_prefix_unconditional_prob']==.2 and self.cfg['fm_prefix_context_noise_std']==.02
                    and self.cfg['fm_prefix_frames']==20 and self.cfg['fm_prefix_condition'], 'Original GT bridge mixture')
            require(self.cfg.get('gradient_diagnostics_every',0)==0, 'No extra gradient diagnostic queries')
            self._install_archive()
            self._phase('OPEN_ORIGINAL_TRAIN_CACHE')
            for binding in self.spec['cache_manifests']:read_bound(binding)
            self.dataset=self.Dataset(self._options('train_cache'),'train',build_cache=False)
            require(len(self.dataset)==38468,'Original train38468')
            orders=np.stack([torch.randperm(38468,generator=torch.Generator().manual_seed(620925+e)).numpy() for e in range(10,15)])
            endpoints={}; restores=[]
            for arm in C.ARMS:
                receipt,endpoint=self._train_arm(arm,orders); restores.append(receipt); endpoints[arm]=endpoint
            require(all(restores[0][k]==restores[1][k] for k in ('model','parent_adam','trainable_layout','rng_after_restore')),'Actual paired restoration mismatch')
            self._save_json('endpoints.json',endpoints)
            receipts,captures=self._generate(endpoints)
            jobs=self._scoring_bundles(receipts,captures)
            decision=self._score_cpu(jobs)
            self._save_json('metrics_result.json',decision); self._event('complete_metrics_only')
            return decision
        except BaseException as exc:
            self._event('STOP_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc),
                        partial_optimizer_step_possible=self.optimizer_step_in_flight,last_clean_checkpoint=self.last_clean_checkpoint,
                        clean_recovery_points_by_arm=self.recovery_points)
            raise
        finally:
            if self.child is not None:
                self.child.kill(); self.child.wait(); self.child=None
            self._release_trainer()
            if self.dataset is not None:
                env=getattr(self.dataset,'lmdb_env',None)
                if env is not None:env.close()
                self.dataset=None
            if host is not None:self._restore_rng(host)
            if host_flags is not None:
                torch.set_num_threads(host_flags['threads'])
                torch.use_deterministic_algorithms(host_flags['deterministic'],warn_only=host_flags['warn_only'])
                torch.backends.cudnn.benchmark=host_flags['benchmark']; torch.backends.cudnn.deterministic=host_flags['cudnn_deterministic']
                torch.backends.cuda.matmul.allow_tf32=host_flags['matmul_tf32']; torch.backends.cudnn.allow_tf32=host_flags['cudnn_tf32']
            if hasattr(self,'old_utils_path'):sys.modules['utils'].__path__=self.old_utils_path
            if hasattr(self,'archive_path') and self.archive_path in sys.path:sys.path.remove(self.archive_path)
