"""Dormant fixed-risk adapter for newly produced E9/A/B endpoints only.

Default import is stdlib/preparation only. No CLI or owner. Public measurement
requires the still-disabled full backend and an explicitly enabled risk spec.
The historical worker/launcher/old endpoint list is never imported or invoked.
"""
import ast
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import types

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_real_backend_v1 as B

TRACKS = ('E9', 'A_nine', 'B_four')
TOTALS = ('original_nine_total', 'selected_four_total')
FIELDS = C.ORIGINAL_TERMS+TOTALS


class ArchivePaths:
    """Restrict unchanged helper OUT references to the current bound sources."""
    def __init__(self, root):
        self.root = Path(root)

    def __truediv__(self, name):
        mapping = {'archived_loss_source.py':'trainers/ddpm_beat_trainer.py',
                   'archived_sources/models/flow_matching.py':'models/flow_matching.py'}
        B.require(name in mapping, 'Only two current archived source aliases')
        return self.root/mapping[name]


def compile_original_helpers(backend, definition):
    source = B.read_bound(definition['original_risk_source']).read_text('utf-8')
    tree = ast.parse(source)
    wanted = ('loss_class', 'fixed_fm_function')
    body = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==name) for name in wanted]
    # Only function definitions, with their original AST. No module constants,
    # imports, historical worker, prepare, run or model_hash entry is executed.
    namespace = dict(ast=ast, types=types, require=B.require,
                     OUT=ArchivePaths(backend.out/'bound_sources'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 'original_risk_pure_factories_only', 'exec'), namespace)
    for relative in ('trainers/ddpm_beat_trainer.py', 'models/flow_matching.py'):
        path = backend.out/'bound_sources'/relative
        B.require(B.file_hash(path)==backend.protocol['source_hashes'][relative], 'Original pure-loss/FM source')
    loss_class, method_names = namespace['loss_class']()
    fm, draws = namespace['fixed_fm_function']()
    B.require(method_names == definition['loss_closure_methods'], 'Exact reviewed pure-loss closure')
    return loss_class, method_names, fm, draws


def loss_scalars(obj, torch):
    """Frozen eval totals, with no live-graph/requires_grad demand or reweighting."""
    obj.backward_G()  # Exact historical loss-only closure, never Tensor.backward.
    terms = obj.loss_terms
    B.require(set(terms)==set(C.ORIGINAL_TERMS), 'All nine original weighted terms')
    for value in list(terms.values())+[obj.final_loss]:
        B.require(torch.is_tensor(value) and value.ndim==0 and value.dtype==torch.float32
                  and not value.requires_grad and bool(torch.isfinite(value)), 'Finite frozen FP32 scalar')
    original = terms[C.ORIGINAL_TERMS[0]].clone()
    for name in C.ORIGINAL_TERMS[1:]:
        original = original+terms[name]
    B.require(torch.equal(original,obj.final_loss), 'Exact original nine-term FP32 addition order')
    selected = terms[C.SELECTED_TERMS[0]]
    for name in C.SELECTED_TERMS[1:]:
        selected = selected+terms[name]
    result = {name:float(terms[name]) for name in C.ORIGINAL_TERMS}
    result.update(original_nine_total=float(obj.final_loss), selected_four_total=float(selected))
    B.require(all(math.isfinite(value) and value>=0 for value in result.values()), 'Nonnegative weighted risk')
    return result


def summarize_rows(rows, grid):
    """Only new scalar rows. No reader of legacy scores or physical quality."""
    B.require(grid['prefix_strata']==['no_prefix','GT20_std002'] and grid['prefix_weights']==[.2,.8],
              'Original prefix aggregation definition')
    B.require(len(rows)==11136, 'Complete fixed-risk row count')
    cells = defaultdict(list)
    seen = set()
    paired = defaultdict(set)
    for row in rows:
        track, split = row['track'], row['split']
        B.require(track in TRACKS and split in ('train','development'), 'Exact new track/split')
        indices = grid['train_indices'] if split=='train' else grid['development_indices']
        windows = 4 if split=='train' else 20
        index = row['cache_index']
        B.require(type(index) is int and index in indices and row['source_axis']==indices.index(index)//windows,
                  'Exact fixed source/window mapping')
        B.require(row['stratum'] in grid['prefix_strata'] and row['seed'] in grid['seeds']
                  and row['flow_time'] in grid['flow_times'], 'Exact fixed probe cell')
        identity = (split,index,row['stratum'],row['seed'],row['flow_time'])
        key = (track,)+identity
        B.require(key not in seen, 'No duplicate scalar row')
        seen.add(key)
        paired[identity].add(track)
        B.require(set(row['losses'])==set(FIELDS), 'Nine terms and both same-definition totals')
        for field,value in row['losses'].items():
            B.require(type(value) in (int,float) and math.isfinite(value) and value>=0, 'Finite original risk row')
            cells[track,split,row['source_axis'],row['stratum'],field].append(value)
    B.require(len(paired)==3712 and all(value==set(TRACKS) for value in paired.values()), 'Fully paired new endpoints')
    mean = lambda values:math.fsum(values)/len(values)
    summaries = {}
    for track in TRACKS:
        summaries[track] = {}
        for split,sources,windows in (('train',4,4),('development',5,20)):
            per_source = []
            for source in range(sources):
                strata = {}
                for stratum in grid['prefix_strata']:
                    for field in FIELDS:
                        B.require(len(cells[track,split,source,stratum,field])==windows*16, 'All tau/noise/window cells')
                    strata[stratum] = {field:mean(cells[track,split,source,stratum,field]) for field in FIELDS}
                combined = {field:.2*strata['no_prefix'][field]+.8*strata['GT20_std002'][field] for field in FIELDS}
                per_source.append(dict(source_axis=source,strata=strata,weighted_risk=combined))
            summaries[track][split] = dict(sources=per_source,
                mean_weighted_risk={field:mean([s['weighted_risk'][field] for s in per_source]) for field in FIELDS},
                mean_by_stratum={s:{field:mean([v['strata'][s][field] for v in per_source]) for field in FIELDS}
                                 for s in grid['prefix_strata']})
    def direction(a,b):
        epsilon = grid['risk_direction_absolute_resolution']+grid['risk_direction_relative_resolution']*abs(a)
        return 'DOWN' if b-a < -epsilon else 'UP' if b-a > epsilon else 'WITHIN_NUMERICAL_RESOLUTION'
    comparisons = {}
    for name,baseline,candidate,own in (('A_vs_E9','E9','A_nine','original_nine_total'),
                                      ('B_vs_E9','E9','B_four','selected_four_total'),
                                      ('B_vs_A','A_nine','B_four',None)):
        splits = {}
        for split in ('train','development'):
            a,b = summaries[baseline][split],summaries[candidate][split]
            fields = {}
            for field in FIELDS:
                av,bv = a['mean_weighted_risk'][field],b['mean_weighted_risk'][field]
                directions = [direction(x['weighted_risk'][field],y['weighted_risk'][field])
                              for x,y in zip(a['sources'],b['sources'])]
                fields[field] = dict(baseline=av,candidate=bv,delta=bv-av,
                    relative_change_percent=100*(bv-av)/av if av else None,source_directions=directions,
                    all_sources_decline=all(value=='DOWN' for value in directions),
                    mean_by_stratum={s:dict(baseline=a['mean_by_stratum'][s][field],candidate=b['mean_by_stratum'][s][field])
                                     for s in grid['prefix_strata']})
            splits[split] = dict(fields=fields,own_objective=own,
                own_objective_all_sources_decline=None if own is None else fields[own]['all_sources_decline'])
        comparisons[name] = dict(baseline_track=baseline,candidate_track=candidate,splits=splits,
            own_objective_declines_on_both_fixed_supports=None if own is None else all(
                splits[s]['own_objective_all_sources_decline'] for s in ('train','development')))
    return dict(status='NEW_ENDPOINT_FIXED_RISK_SCALARS_COMPLETE_NOT_QUALITY_OR_CONVERGENCE',
        risk=summaries,comparisons=comparisons,aggregate_scalar_count=66,
        different_objective_totals_never_compared_to_each_other=True,
        aggregation='Equal windows/tau/noise within source, prefix0.2/0.8, equal sources within split',
        historical_missing_field_byte_identity_certified=False,population_risk_measured=False,
        sufficient_training_proven=False,objective_bias_proven=False,quality_evaluated=False)


class RiskWriter:
    def __init__(self, backend):
        self.backend = backend
        self.root = backend.out/'fixed_risk'
        B.require(not self.root.exists(), 'Exclusive fixed-risk stage; no retry')
        self.root.mkdir()
        self.parts, self.pending, self.rows = [], [], []
        self.output_bytes = 0
        self.write_failed = False

    def save(self, name, value, *, terminal=False):
        if not terminal:
            self.backend._check()
        try:
            raw = json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
            B.require(len(raw)<=1<<20 and self.output_bytes+len(raw)<=32<<20, 'Risk JSON quotas')
            target = (self.root/name).resolve()
            B.require(target.is_relative_to(self.root), 'Risk output boundary')
            with target.open('xb') as stream:
                stream.write(raw)
        except BaseException:
            self.write_failed = True
            raise
        self.output_bytes += len(raw)
        return dict(path=str(target),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

    def append(self, row):
        B.require(len(self.rows)<11136, 'Exact scalar-row ceiling')
        self.rows.append(row)
        self.pending.append(row)
        if len(self.pending)==256:
            self.flush()

    def flush(self, *, terminal=False):
        if self.pending:
            part = self.save('rows_%03d.json'%len(self.parts),self.pending,terminal=terminal)
            self.parts.append(part)
            self.pending = []

    def complete(self, grid, receipt):
        self.flush()
        B.require(len(self.rows)==11136, 'No partial fixed-risk PASS')
        index = dict(storage='fixed_risk_lossless_JSON_shards_v1',rows=11136,
                     row_canonical_sha256=C.digest(self.rows),parts=self.parts)
        index_binding = self.save('row_index.json',index)
        saved_index = json.loads(B.read_bound(index_binding).read_text('utf-8'))
        B.require(saved_index==index, 'Exact persisted risk index')
        restored = []
        for part in saved_index['parts']:
            restored.extend(json.loads(B.read_bound(part).read_text('utf-8')))
        B.require(restored==self.rows and C.digest(restored)==index['row_canonical_sha256'], 'Exact full risk row reconstruction')
        self.save('summary.json',summarize_rows(restored,grid))
        self.save('completion.json',receipt)
        return dict(status='FIXED_RISK_NEW_ENDPOINTS_COMPLETE',root_calls=768,rows=11136,
            row_index=self.binding('row_index.json'),summary=self.binding('summary.json'),completion=self.binding('completion.json'))

    def binding(self, name):
        path = self.root/name
        return dict(path=str(path),bytes=path.stat().st_size,sha256=B.file_hash(path))


class FixedRiskAdapter:
    def __init__(self, backend, definition, endpoints, receipts):
        self.backend,self.definition,self.endpoints,self.receipts = backend,definition,endpoints,receipts
        self.used = False
        self.calls = 0

    def _input_data(self):
        b,d = self.backend,self.definition
        np = b.np
        with np.load(B.read_bound(d['input_bindings']['development_features']),allow_pickle=False) as z:
            dev_f = {k:z[k].copy() for k in z.files}
        with np.load(B.read_bound(d['input_bindings']['development_labels']),allow_pickle=False) as z:
            dev_l = {k:z[k].copy() for k in z.files}
        with np.load(B.read_bound(d['input_bindings']['training_bank']),allow_pickle=False) as z:
            indices = z['indices'].tolist()
            B.require(len(indices)==len(set(indices)), 'Training bank index uniqueness')
            take = [indices.index(i) for i in d['grid']['train_indices']]
            tr = {k:z[k][take].copy() for k in ('motion','aud_feat','pretrain_aud_feat','id','sem')}
            for key in ('aa_mean','face_mean','face_std'):
                B.require(np.array_equal(z[key],dev_l[key]), 'Train/dev normalization')
            B.require(np.array_equal(np.maximum(z['aa_std'],.01),dev_l['aa_std']), 'Original AA std floor')
        B.require(dev_f['indices'].tolist()==dev_l['indices'].tolist()==d['grid']['development_indices'], 'Fixed dev100 order')
        data = dict(train=dict(**tr,indices=d['grid']['train_indices']),
            development=dict(motion=dev_l['target'],sem=dev_l['sem'],aud_feat=dev_f['aud_feat'],
                pretrain_aud_feat=dev_f['pretrain_aud_feat'],id=dev_f['id'],indices=d['grid']['development_indices']))
        for split,bank in data.items():
            n = 16 if split=='train' else 100
            B.require(bank['motion'].shape==(n,34,192) and bank['sem'].shape==(n,34), 'Fixed FP32 motion/sem support')
            for key in ('motion','sem','aud_feat','pretrain_aud_feat'):
                B.require(bank[key].dtype==np.float32 and np.isfinite(bank[key]).all(), 'Finite FP32 recovered input')
            ids = bank['id']
            B.require(ids.size==n and np.isfinite(ids).all() and ((ids>=0)&(ids<30)&(ids==np.floor(ids))).all(), 'Original speaker IDs')
        return data,dev_l

    def _models(self):
        b = self.backend
        B.require(set(self.endpoints)==set(C.ARMS), 'Both newly produced endpoints')
        models = [dict(track='E9',binding=b.spec['parent'],model_sha256=b.protocol['parent_model_sha256'],epoch=9,total_it=3010)]
        for arm in C.ARMS:
            endpoint = self.endpoints[arm]
            expected = (b.out/arm/'model/e014.tar').resolve()
            B.require(Path(endpoint['path']).resolve()==expected and endpoint['arm']==arm
                      and endpoint['epoch']==14 and endpoint['additional_updates']==755
                      and C.sha(endpoint['model_sha256']), 'Only this run e014 endpoint')
            models.append(dict(track=arm,binding={k:endpoint[k] for k in ('path','bytes','sha256')},
                               model_sha256=endpoint['model_sha256'],epoch=14,total_it=4515))
        return models

    def run(self):
        # Deliberately closed before paths, payloads, model construction or callbacks.
        B.require(B.LIVE_BACKEND_ENABLED and self.backend.spec['training_authorized'] is True
                  and self.definition['execution_enabled'] is True, 'FIXED_RISK_DISABLED_WITH_FULL_RUN')
        B.require(not self.used, 'One fixed-risk attempt, no retry')
        self.used = True
        b,d = self.backend,self.definition
        B.require(b.trainer is None and b.training_model_calls==3010 and b.generation_model_calls==24000
                  and b.model_calls==27010, 'After the original complete training/generation, no extra fields')
        C.check_generation_barrier(self.receipts)
        for receipt in self.receipts:
            expected = (b.out/'captures'/(receipt['case_id']+'_'+receipt['track']+'.npz')).resolve()
            B.require(Path(receipt['file']['path']).resolve()==expected, 'Current generated capture path')
            B.read_bound(receipt['file'])
        b._phase('FIXED_RISK_E9_A_B',600)
        writer = RiskWriter(b)
        torch = b.torch
        host = b._rng()
        host_sha = b._rng_hash()
        states = []
        model = hook = None
        max_batch_error = 0.0
        try:
            cfg = b.cfg
            B.require(cfg['classifier_free'] is False and cfg['diversity_loss_weight']==0
                      and cfg['rot_6d'] is False, 'Original fixed-risk loss domain')
            Loss,method_names,fm,draws = compile_original_helpers(b,d)
            from utils.prefix_conditioning import normalize_prefix_condition
            data,dev_l = self._input_data()  # No dev GT is opened before the all30 barrier.
            models = self._models()
            for m in models:
                b._check()
                before_calls = self.calls
                b._seed(241025)
                opt = types.SimpleNamespace(**cfg)
                opt.device = b.device
                model = b.Model(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
                    aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
                    num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
                state = torch.load(str(B.read_bound(m['binding'])),map_location='cpu',mmap=True,weights_only=False)
                B.require(state['ep']==m['epoch'] and state['total_it']==m['total_it'], 'Checkpoint epoch/microbatch identity')
                model.load_state_dict(state['encoder'],strict=True)
                del state
                model.requires_grad_(False);model.eval();model.to(opt.device)
                B.require(all(p.dtype==torch.float32 for p in model.parameters()), 'Fixed-risk full FP32 model')
                before = b.nested_hash(model.state_dict())
                B.require(before==m['model_sha256'], 'Exact selected endpoint state')
                def count(module,args):
                    b._check()
                    B.require(self.calls<768, 'No extra fixed-risk root call')
                    self.calls+=1;b.model_calls+=1
                    b._event('fixed_risk_forward',track=m['track'],risk_root_calls=self.calls)
                hook = model.register_forward_pre_hook(count)
                try:
                    for split,bank in data.items():
                        n = len(bank['indices'])
                        for stratum,stratum_name in enumerate(d['grid']['prefix_strata']):
                            for seed in d['grid']['seeds']:
                                noises,contexts = [],[]
                                for idx in bank['indices']:
                                    g = torch.Generator().manual_seed(seed+int(idx)*101+(10000000 if split=='development' else 0))
                                    noises.append(torch.randn(34,192,generator=g))
                                    contexts.append(torch.randn(34,192,generator=g)*.02)
                                noise,context = torch.stack(noises),torch.stack(contexts)
                                for tau in d['grid']['flow_times']:
                                    for start in range(0,n,16):
                                        stop = min(start+16,n);length=stop-start
                                        b._check()
                                        x = torch.from_numpy(bank['motion'][start:stop]).to(opt.device)
                                        gt = torch.zeros_like(x);mask=torch.zeros_like(x,dtype=torch.bool)
                                        if stratum:
                                            gt[:,:20]=x[:,:20]+context[start:stop,:20].to(opt.device)
                                            mask[:,:20]=True
                                        condition=normalize_prefix_condition(x,dict(gt=gt,outpainting_mask=mask))
                                        features=dict(audio_emb=torch.from_numpy(bank['aud_feat'][start:stop]).to(opt.device),
                                            person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['id'][start:stop]).to(opt.device).long().reshape(-1),num_classes=30).float(),
                                            length=torch.full((length,),34,dtype=torch.long,device=opt.device),pe_type=opt.PE,
                                            add_cond={'pretrain_aud_feat':torch.from_numpy(bank['pretrain_aud_feat'][start:stop]).to(opt.device)},y=condition)
                                        draws.noise,draws.tau,draws.noise_draws,draws.time_draws=noise[start:stop].to(opt.device),tau,0,0
                                        rng=b._rng_hash()
                                        with torch.no_grad():
                                            output=fm(types.SimpleNamespace(prefix_condition=True),model,x,None,features)
                                        B.require(draws.noise_draws==draws.time_draws==1 and b._rng_hash()==rng,
                                                  'Exact fixed draws, no model global-RNG consumption')
                                        B.require(all(torch.isfinite(v).all() for v in output.values()), 'Finite original FM outputs')
                                        cpu={k:v.detach().cpu() for k,v in output.items()}
                                        cpu_condition={k:v.detach().cpu() for k,v in condition.items()}
                                        def losses(selection):
                                            obj=Loss();obj.opt=opt;obj.epoch=9
                                            obj.mse_criterion=torch.nn.MSELoss(reduction='none')
                                            obj.real_noise=cpu['target'][selection];obj.fake_noise=cpu['pred'][selection]
                                            obj.real_x0=cpu['target_x0'][selection];obj.fake_x0=cpu['pred_x0'][selection]
                                            obj.real_vel=cpu['target_vel'][selection];obj.fake_vel=cpu['pred_vel'][selection]
                                            obj.real_acc=cpu['target_acc'][selection];obj.fake_acc=cpu['pred_acc'][selection]
                                            obj.in_sem=torch.from_numpy(bank['sem'][start:stop])[selection]
                                            obj.src_mask=torch.ones(obj.real_x0.shape[:2])
                                            obj.fm_prefix_condition={k:v[selection] for k,v in cpu_condition.items()}
                                            obj.axis_angle_mean=torch.from_numpy(dev_l['aa_mean'])
                                            obj.axis_angle_std=torch.from_numpy(dev_l['aa_std'])
                                            obj.face_mean=dev_l['face_mean'];obj.face_std=dev_l['face_std']
                                            with torch.no_grad():
                                                return loss_scalars(obj,torch)
                                        all_losses=losses(slice(None))
                                        row_losses=[losses(slice(i,i+1)) for i in range(length)]
                                        for key,value in all_losses.items():
                                            delta=abs(sum(row[key] for row in row_losses)/length-value)
                                            max_batch_error=max(max_batch_error,delta)
                                            B.require(delta<=d['grid']['scalar_batch_vs_sample_absolute_tolerance']+
                                                      d['grid']['scalar_batch_vs_sample_relative_tolerance']*abs(value),
                                                      'Original batch/sample reduction tolerance: '+key)
                                        for i,loss in enumerate(row_losses):
                                            writer.append(dict(track=m['track'],split=split,cache_index=int(bank['indices'][start+i]),
                                                source_axis=(start+i)//(4 if split=='train' else 20),stratum=stratum_name,
                                                seed=seed,flow_time=tau,losses=loss))
                                        del output,cpu,cpu_condition,x,features,condition
                finally:
                    hook.remove();hook=None
                after=b.nested_hash(model.state_dict())
                B.require(after==before and all(p.grad is None and not p.requires_grad for p in model.parameters()),
                          'Endpoint parameters/buffers/gradients unchanged')
                B.require(self.calls-before_calls==256, 'Exact fixed grid256 calls per endpoint')
                states.append(dict(track=m['track'],before_sha256=before,after_sha256=after,root_calls=256,
                                   checkpoint_binding=m['binding']))
                del model;model=None
                gc.collect();torch.cuda.empty_cache()
            B.require(self.calls==768 and b.model_calls==27778, 'Complete risk and whole root-field accounting')
            b._restore_rng(host)
            B.require(b._rng_hash()==host_sha, 'Exact phase RNG restoration')
            receipt=dict(status='FIXED_RISK_NEW_ENDPOINTS_COMPLETE_NOT_QUALITY',risk_root_calls=self.calls,
                whole_root_calls=b.model_calls,rows=len(writer.rows),model_states=states,loss_closure_methods=method_names,
                definition_binding=b.spec['fixed_risk_definition'],batch_sample_max_abs_difference=max_batch_error,
                phase_RNG_restored=True,optimizer_constructed=False,backward_or_VJP=0,optimizer_updates=0,
                sampling_calls=0,physical_quality_scores=0,automatic_retry=False)
            return writer.complete(d['grid'],receipt)
        except BaseException as exc:
            flush_error = None
            if not writer.write_failed:
                try:
                    writer.flush(terminal=True)
                except BaseException as flush_exc:
                    flush_error = type(flush_exc).__name__+': '+str(flush_exc)
            writer.save('STOP.json',dict(status='STOP_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc),
                risk_root_calls=self.calls,whole_root_calls=b.model_calls,rows=len(writer.rows),partial_parts=writer.parts,
                unpersisted_rows=len(writer.pending),partial_flush_error=flush_error,
                completed_model_states=states,quality_evaluated=False),terminal=True)
            raise
        finally:
            if hook is not None:
                hook.remove()
            model=None
            gc.collect();torch.cuda.empty_cache()
            b._restore_rng(host)
