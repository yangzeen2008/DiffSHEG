"""Import23 current certified metrics; measure only7 missing jobs and JSON."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
from assets import c010_matched_exposure_metrics_only_scope_v3 as P
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets.c010_matched_exposure_carried_metric_io_v1 import CarriedMetricIO
from assets.c010_matched_exposure_training_v1 import clone,require
from utils import c010_auxiliary_bundle_real_backend_v1 as B

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_matched_exposure_metrics_only_real_LAN_20261108_once_v3'

def manifest(protocol,pid):
    result=P.manifest(protocol,pid);origin=protocol['completed_scoring_origin']
    require(origin['family']==str(SOURCE) and len(origin['jobs'])==30 and len(origin['metrics'])==23
        and len(origin['missing_jobs'])==7,'Exact current23 metrics and seven missing jobs')
    files=[]
    for job in origin['jobs']:files.extend([job['bundle'],job['metadata']])
    files.extend(x['binding'] for x in origin['metrics']);files.extend(origin['risk_parts']);files.extend(origin['risk_bindings'].values())
    gated=set(result['generation_gated_files'])
    for binding in files:
        path=Path(binding['path'])
        require(path.is_relative_to(SOURCE/'evaluation') and path.suffix in ('.npz','.json') and 0<binding['bytes']<=1<<20,
            'Only explicit current output bytes; no other history')
        result['read_only_files'].append(dict(binding,readers=['worker']));gated.add(binding['path'])
    result['generation_gated_files']=sorted(gated)
    result['read_only_files']=list({x['path']:x for x in result['read_only_files']}.values())
    result['carried_candidate_metric_bindings']={'metrics/'+x['case_id']+'_'+x['track']+'.json':copy.deepcopy(x['binding'])
        for x in origin['metrics'] if x['track']!='E9'}
    require(len(result['carried_candidate_metric_bindings'])==13,'Thirteen actual candidate packets, not fictitious CPU exits')
    return result

class ImportIO(CarriedMetricIO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.imported_candidates=copy.deepcopy(self.manifest['carried_candidate_metric_bindings'])
        require(len(self.imported_candidates)==13,'Exact frozen partial current panel')
        for relative,binding in self.imported_candidates.items():
            require(relative in self.rules and self.rules[relative]==dict(kind='json',cap=1<<20,writers=['physical_scorer'],mode='create_once')
                and Path(binding['path']).name==Path(relative).name,'Only exact previously complete candidate metrics')
            self.rules[relative]=dict(self.rules[relative],writers=['worker'])
    def seal_file(self,path):
        path=Path(path).resolve();relative=self._relative(path)
        if relative in self.imported_candidates:
            binding=self.imported_candidates[relative]
            require(self.role=='worker' and self.generation_unlocked and path.stat().st_size==binding['bytes']
                and hashlib.sha256(path.read_bytes()).hexdigest()==binding['sha256'],'Exact certified metric bytes only after current all30')
        return super().seal_file(path)

class EvaluationContext(P.EvaluationContext):
    authorize=clone(P.EvaluationContext.authorize,current_manifest=manifest)
    install_io=clone(E.E.EvaluationContext.install_io,EvaluationIO=ImportIO)
    def __init__(self,grant,**kwargs):
        super().__init__(grant,**kwargs);origin=self.protocol['completed_scoring_origin']
        caps={'FIXED_RISK_E9_A_B':origin['risk_reuse_seconds_remaining'],'PREPARE_CPU_SCORE_INPUTS':origin['prepare_inputs_seconds_remaining'],
            'CPU_SCORE_ONLY':origin['score_seconds_remaining']}
        self.effective_phases=tuple((name,caps.get(name,value)) for name,value in self.effective_phases)
        require(all(0<caps[name]<dict(P.S.R.PHASES)[name] for name in caps),'No reused phase receives a fresh cap')
    def resource_snapshot(self):
        require('torch' not in sys.modules,'Actual CPU-only worker/child has not imported Torch')
        result=super().resource_snapshot();result.update(current_CPU_only_actor=True,torch_imported=False)
        return result

class EvaluationServices(P.EvaluationServices):
    _initialize_owned=clone(P.EvaluationServices._initialize_owned,EvaluationContext=EvaluationContext)

def reuse_risk(backend):
    backend._phase('FIXED_RISK_E9_A_B');origin=backend.context.protocol['completed_scoring_origin']
    parts=[N._copy_binding(backend,b,'fixed_risk/'+Path(b['path']).name) for b in origin['risk_parts']]
    old_index=json.loads(B.read_bound(origin['risk_bindings']['row_index.json']).read_text('utf-8'))
    require(old_index['parts']==origin['risk_parts'] and old_index['rows']==11136,'Complete current risk scalar index')
    index=dict(old_index,parts=parts);backend._save_json('fixed_risk/row_index.json',index)
    result={name:N._copy_binding(backend,origin['risk_bindings'][name+'.json'],'fixed_risk/'+name+'.json') for name in ('summary','completion')}
    result.update(status='REUSED_COMPLETE_RISK_ROWS',root_calls=768,rows=11136,
        row_index=backend._file_binding(backend.out/'fixed_risk/row_index.json'),current_worker_new_risk_calls=0)
    backend.model_calls=24768
    return result

def copy_jobs(backend,receipts,captures):
    backend._phase('PREPARE_CPU_SCORE_INPUTS');origin=backend.context.protocol['completed_scoring_origin']
    old_e9={(j['case_id'],j['track']):j for j in backend.carried_E9['jobs']};jobs=[]
    for source in origin['jobs']:
        key=source['case_id'],source['track'];name=key[0]+'_'+key[1]
        require(key in captures,'Same exact current generation case')
        if key in old_e9:
            job=old_e9[key]
            require(all(job[k]['sha256']==source[k]['sha256'] for k in ('bundle','metadata')),'Identical carried E9 input bytes')
        else:
            job=dict(case_id=key[0],track=key[1],bundle=N._copy_binding(backend,source['bundle'],'scoring_inputs/'+name+'.npz'),
                metadata=N._copy_binding(backend,source['metadata'],'scoring_inputs/'+name+'.json'))
        jobs.append(job)
    indexed={(j['case_id'],j['track']):j for j in jobs};carried={};logical=set()
    for row in origin['metrics']:
        key=row['case_id'],row['track'];job=indexed[key];relative='metrics/'+key[0]+'_'+key[1]+'.json'
        if key[1]!='E9':
            binding=N._copy_binding(backend,row['binding'],relative);logical.add(key[0]+'_'+key[1])
        else:binding=backend._file_binding(backend.out/relative)
        packet=json.loads(Path(binding['path']).read_text('utf-8'))
        require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'
            and packet['input_bundle_sha256']==job['bundle']['sha256'] and packet['metadata_sha256']==job['metadata']['sha256'],
            'Certified previous metric belongs to these unchanged input bytes')
        carried[key]=job
    require(len(carried)==23 and len(logical)==13 and not backend.context.role_completed,'Fresh role, exact carried coverage')
    backend.carried_metric_jobs=carried
    # Original all20 producer barrier now has explicit logical coverage from13
    # authenticated prior outputs. No past PID or exit is inserted into this
    # role's actual CPU identity registry or natural-exit receipts.
    backend.context.role_completed.update(logical);backend.context.role_attempts.update(logical)
    backend._save_json('scoring_jobs.json',dict(jobs=jobs,label_provider_calls=0,carried_label_provider_calls=10,
        opaque_same_input_bytes=True,carried_metric_packets=23,current_missing_producers=7))
    return jobs

def score_method():
    original=P.score_method()
    # Reuse its original numerical score function, changing only producer dispatch.
    numerical=dict(zip(original.__code__.co_freevars,[x.cell_contents for x in original.__closure__]))['original']
    def invoke(backend,jobs):
        context=backend.context
        class Proxy:
            def __getattr__(self,name):return getattr(context,name)
            def spawn_role(self,role,*,job=None):
                if role=='physical_scorer' and (job['case_id'],job['track']) in backend.carried_metric_jobs:
                    require(job==backend.carried_metric_jobs[job['case_id'],job['track']],'Only authenticated completed23 skip a producer');return None
                return context.spawn_role(role,job=job) if job is not None else context.spawn_role(role)
        backend.context=Proxy()
        try:return numerical(backend,jobs)
        finally:backend.context=context
    return invoke

_facade=types.SimpleNamespace(**vars(N));_facade.scoring_bundle_method=lambda:copy_jobs
run_remaining=E.constant_clone(P.run_remaining,{21:8,20:7},globals_changes=dict(N=_facade,reuse_risk=reuse_risk,score_method=score_method))
