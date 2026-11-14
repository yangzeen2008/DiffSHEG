"""Default-closed v2 bridge; unchanged numerical stages plus observed resource reporting.

No numerical imports or work at module scope. Only the independently gated
owner may reach run_owned. Old run/admission methods and all old specs remain
unchanged. This source has not been dynamically validated.
"""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import time

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
from assets.c010_auxiliary_bundle_risk_quality_backend_v1 import RiskQualityBackend
from assets.c010_lmdb_mapping_cycle_v1 import training_dataset_with_bounded_mapping
from assets.c010_lmdb_mapping_arm_reset_v1 import reset_training_mapping_for_arm
from assets.c010_owned_runtime_control_20261106_single_v4 import checked, read_json, require, spawn_role


def owned_risk_guard(adapter):
    b=adapter.backend
    b.context.authorize()
    require(b.context.protocol['stage_bridge_enabled'] is True,'Separate owned risk admission bridge disabled')
    checked(b.spec['fixed_risk_definition'])
    checked(b.context.protocol['risk_source'])
    require(adapter.definition==read_json(b.spec['fixed_risk_definition']['path']),
            'Use the unchanged disabled definition as a numerical declaration only')
    require(b.context.io.installed and b.context.io.generation_unlocked,'Early installed IO and all30 barrier')


def owned_risk_type(context):
    """Replace one admission statement only; retain every numerical AST node.

    This is an explicit alternative admission path under the new owner, not a
    mutation of B.LIVE_BACKEND_ENABLED or of the original frozen adapter.
    """
    context.authorize()
    require(context.protocol['stage_bridge_enabled'] is True,'Owned stage bridge disabled')
    source=checked(context.protocol['risk_source'])
    tree=ast.parse(source.read_text('utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FixedRiskAdapter')
    original=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    require('FIXED_RISK_DISABLED_WITH_FULL_RUN' in ast.unparse(original.body[0]),'Exact original first admission')
    method=copy.deepcopy(original)
    method.body[0]=ast.parse('owned_risk_guard(self)').body[0]
    require(ast.dump(ast.Module(body=method.body[1:],type_ignores=[]),include_attributes=False)==
            ast.dump(ast.Module(body=original.body[1:],type_ignores=[]),include_attributes=False),
            'All original risk body nodes preserved')
    module=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]))
    namespace=dict(vars(R),owned_risk_guard=owned_risk_guard)
    exec(compile(module,str(source)+':owned_admission_only','exec'),namespace)
    return type('OwnedFixedRiskAdapter',(R.FixedRiskAdapter,),{'run':namespace['run']})


class OwnedBackend(RiskQualityBackend):
    def __init__(self,spec,context):
        super().__init__(spec)
        self.context=context

    def _install_archive(self):
        super()._install_archive()
        self.Dataset=training_dataset_with_bounded_mapping(self.Dataset)

    def _prepare_training_mapping(self,arm):
        require(self.dataset is not None and arm in C.ARMS,'Original named arm and dataset required')
        return reset_training_mapping_for_arm(self.dataset,arm)

    def _restore_parent(self,arm):
        self._prepare_training_mapping(arm)
        return super()._restore_parent(arm)

    def _counts(self):
        return {key:getattr(self,key) for key in ('model_calls','training_model_calls',
            'generation_model_calls','update_attempts','completed_updates')}

    def _check(self):
        self.context.observe_resources(getattr(self,'torch',None),getattr(self,'device',None))
        self.context.check(self._counts())
        super()._check()

    def _phase(self,name,seconds=None):
        # The canonical absolute deadline is never renewed by an inherited stage.
        self.stage_deadline=self.context.enter_phase(name)
        self.phase=self.context.phase
        self._check();self._event('phase_start')

    def _save_json(self,relative,value):
        path=self.out/relative
        require(path.resolve().is_relative_to(self.out),'Owned JSON boundary')
        path.parent.mkdir(parents=True,exist_ok=True)
        with self.context.io.open_bounded(path,'x') as stream:
            stream.write(json.dumps(value,indent=2,allow_nan=False))

    def _event(self,event,**fields):
        row=dict(event=event,phase=self.phase,elapsed_seconds=time.monotonic()-self.started,
                 **self._counts(),**fields)
        if event in ('phase_start','STOP_NO_AUTOMATIC_RETRY','complete_metrics_only'):
            row['observed_resources']=self.context.resource_snapshot()
        with self.context.io.open_bounded(self.out/'events.jsonl','a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')

    def _clean_checkpoint(self,arm,epoch,updates):
        t=self.trainer
        require(not self.optimizer_step_in_flight and all(p.grad is None or not self.torch.any(p.grad)
                for p in t.encoder.parameters()),'Checkpoint only at a clean accumulation boundary')
        target=self.out/arm/'model'/('e%03d.tar'%epoch)
        target.parent.mkdir(parents=True,exist_ok=True)
        require(not target.exists(),'No checkpoint overwrite')
        tmp=target.with_suffix('.partial')
        with self.context.io.checkpoint_transaction(arm,epoch):
            # Original serializer, epoch/total_it and RNG payload are unchanged.
            t.save(str(tmp),epoch,3010+(epoch-9)*301,None,None,None,99999,99999,0)
            os.replace(tmp,target)
            rng_file=target.with_suffix('.rng')
            with self.context.io.open_bounded(rng_file,'xb') as stream:
                self.torch.save(dict(rng=self._rng(),arm=arm,epoch=epoch,next_epoch=epoch+1,
                    additional_updates=updates,zero_accumulation=True,parent_sha256=self.spec['parent']['sha256'],
                    spec_sha256=C.digest(self.spec)),stream)
        self.last_clean_checkpoint=dict(path=str(target),bytes=target.stat().st_size,sha256=B.file_hash(target),
            rng_path=str(rng_file),rng_sha256=B.file_hash(rng_file),arm=arm,epoch=epoch,
            additional_updates=updates,model_sha256=self.nested_hash(t.encoder.state_dict()))
        self.recovery_points[arm]=copy.deepcopy(self.last_clean_checkpoint)
        self._event('clean_recovery_point',checkpoint=self.last_clean_checkpoint)
        return copy.deepcopy(self.last_clean_checkpoint)

    def _generate(self,endpoints):
        receipts,captures=super()._generate(endpoints)
        for row in receipts:self.context.io.seal_file(row['file']['path'])
        self.context.io.unlock_generation_inputs(receipts)
        return receipts,captures

    def _scoring_bundles(self,receipts,captures):
        definition=read_json(checked(self.spec['fixed_risk_definition']))
        endpoints=read_json(self.out/'endpoints.json')
        Adapter=owned_risk_type(self.context)
        self.fixed_risk_result=Adapter(self,definition,endpoints,receipts).run()
        # Explicitly call the original bundle body, avoiding the old closed risk
        # admission entry. Inputs, transforms, labels and numeric code are reused.
        jobs=B.RealBackend._scoring_bundles(self,receipts,captures)
        for job in jobs:self.context.io.seal_file(job['bundle']['path'])
        return jobs

    def _score_cpu(self,jobs):
        self._phase('CPU_SCORE_ONLY')
        checked(self.spec['metric_producer']);checked(self.spec['quality_consumer'])
        checked(self.spec['quality_evaluator'])
        results=[]
        for job in jobs:
            self._check()
            dest=self.out/'metrics'/(job['case_id']+'_'+job['track']+'.json')
            dest.parent.mkdir(exist_ok=True)
            spawn_role(self.context,'physical_scorer',job=job)
            packet=read_json(dest)
            require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS','Metric-only receipt')
            results.append(dict(case_id=job['case_id'],track=job['track'],path=str(dest),sha256=B.file_hash(dest)))
        metric_result=dict(status='METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION',cases=results,quality_admission='NOT_EVALUATED')
        self._save_json('metric_only_result.json',metric_result)
        manifest=dict(schema='c010_auxiliary_bundle_quality_consumer_manifest_v1',origin='prospective_capture',
            parent_checkpoint_sha256=self.spec['parent']['sha256'],motion_cache_id=C.VAL_CACHE_ID,precision='float32',
            source_registry_binding=self.spec['source_registry'],generation_binding=self._file_binding(self.out/'generation_complete.json'),
            jobs_binding=self._file_binding(self.out/'scoring_jobs.json'),metrics_binding=self._file_binding(self.out/'metric_only_result.json'))
        self._save_json('quality_consumer_manifest.json',manifest)
        spawn_role(self.context,'decision_consumer')  # Same 900-second deadline.
        self._check()
        status_path=self.out/'quality_decision/consumer_status.json';index_path=self.out/'quality_decision/index.json'
        status,index=read_json(status_path),read_json(index_path)
        require(status['status']=='JSON_DECISION_CONSUMER_COMPLETED' and status['error'] is None
                and status['model_calls']==status['optimizer_updates']==status['new_measurements']==0,
                'Completed JSON decision only')
        require(index['schema']=='c010_auxiliary_bundle_full_network_quality_decision_v1'
                and index['evidence_origin']=='prospective_capture' and index['decision']!='INCOMPLETE_EVIDENCE_STOP'
                and set(index['comparisons'])=={'A_vs_E9','B_vs_E9','B_vs_A'} and index['source_count']==5
                and index['seed_cases']==10 and index['default_promotion'] is False
                and index['runtime_admission']=='NOT_EVALUATED','Complete fixed-panel numerical decision')
        risk=self.fixed_risk_result
        require(risk['status']=='FIXED_RISK_NEW_ENDPOINTS_COMPLETE' and risk['root_calls']==768
                and risk['rows']==11136 and self.model_calls==27778,'Exact complete fixed risk and root counts')
        for name in ('row_index','summary','completion'):checked(risk[name])
        return dict(status='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION',
            numerical_decision=index['decision'],quality_admission='NUMERICAL_DEVELOPMENT_SCREEN_ONLY',
            runtime_admission='NOT_EVALUATED',default_promotion=False,decision_index=self._file_binding(index_path),
            consumer_status=self._file_binding(status_path),metric_result=metric_result,fixed_risk=risk,
            training_sufficiency_proven=False,objective_bias_proven=False)

    def run_owned(self):
        self.context.authorize()  # Closed before numerical imports, IO or model.
        require(self.context.io is not None and self.context.io.installed,'Early IO must already be installed')
        require(not self.used,'Single use; no retry/resume')
        self.used=True
        self.out=self.context.root;self.started=self.context.grant['worker_active_started']
        self.spec.update(output=str(self.out),training_authorized=True,
            owner_budget=copy.deepcopy(self.context.protocol['proposed_limits']['original_backend_budget_projection']))
        self.context.enter_phase('SETUP')
        import numpy as np
        import torch
        self.np,self.torch=np,torch;self.device=torch.device('cuda:0')
        host=None;host_flags=None
        try:
            require(torch.cuda.is_available(),'Declared CUDA device unavailable')
            require(torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled(),'Fresh FP32 worker without autocast')
            host=self._rng()
            host_flags=dict(threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32)
            torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            self.cfg=read_json(checked(self.spec['original_config']))
            require((self.cfg['batch_size'],self.cfg['grad_accum_steps'],self.cfg['n_poses'],self.cfg['dim_pose'])==(128,2,34,141),'Original fixed shape/batch')
            require(self.cfg['fm_prefix_unconditional_prob']==.2 and self.cfg['fm_prefix_context_noise_std']==.02
                    and self.cfg['fm_prefix_frames']==20 and self.cfg['fm_prefix_condition'],'Original GT bridge mixture')
            require(self.cfg.get('gradient_diagnostics_every',0)==0,'No extra gradient diagnostic queries')
            self._install_archive()
            self._phase('OPEN_ORIGINAL_TRAIN_CACHE')
            for item in self.spec['cache_manifests']:checked(item)
            self.dataset=self.Dataset(self._options('train_cache'),'train',build_cache=False)
            require(len(self.dataset)==38468,'Original train38468')
            orders=np.stack([torch.randperm(38468,generator=torch.Generator().manual_seed(620925+e)).numpy() for e in range(10,15)])
            endpoints={};restores=[]
            for arm in C.ARMS:
                receipt,endpoint=self._train_arm(arm,orders);restores.append(receipt);endpoints[arm]=endpoint
            require(all(restores[0][k]==restores[1][k] for k in ('model','parent_adam','trainable_layout','rng_after_restore')),'Actual paired restoration mismatch')
            self._save_json('endpoints.json',endpoints)
            receipts,captures=self._generate(endpoints)
            jobs=self._scoring_bundles(receipts,captures)
            decision=self._score_cpu(jobs)
            self._phase('FINAL_EVIDENCE_AUDIT')
            require(self._counts()==dict(model_calls=27778,training_model_calls=3010,generation_model_calls=24000,
                update_attempts=1510,completed_updates=1510),'Exact final counters')
            self.context.check(self._counts(),force=True)
            self._save_json('metrics_result.json',decision);self._event('complete_metrics_only')
            return decision
        except BaseException as exc:
            try:self._event('STOP_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc),
                partial_optimizer_step_possible=self.optimizer_step_in_flight,last_clean_checkpoint=self.last_clean_checkpoint,
                clean_recovery_points_by_arm=self.recovery_points)
            except BaseException:pass  # The owner must still publish terminal failure on a full disk/log.
            raise
        finally:
            self.context.observe_resources(torch,self.device,force=True)
            self.context.begin_cleanup()
            self._release_trainer()
            if self.dataset is not None:
                env=getattr(self.dataset,'lmdb_env',None)
                if env is not None:env.close()
                self.dataset=None
            if host is not None:self._restore_rng(host)
            if host_flags is not None:
                torch.set_num_threads(host_flags['threads'])
                torch.use_deterministic_algorithms(host_flags['deterministic'],warn_only=host_flags['warn_only'])
                torch.backends.cudnn.benchmark=host_flags['benchmark'];torch.backends.cudnn.deterministic=host_flags['cudnn_deterministic']
                torch.backends.cuda.matmul.allow_tf32=host_flags['matmul_tf32'];torch.backends.cudnn.allow_tf32=host_flags['cudnn_tf32']
            if hasattr(self,'old_utils_path'):sys.modules['utils'].__path__=self.old_utils_path
            if hasattr(self,'archive_path') and self.archive_path in sys.path:sys.path.remove(self.archive_path)
