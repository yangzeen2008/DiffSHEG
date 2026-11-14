"""Only new W544 routing, provenance, physical-strength and scoring CPU checks.

No real labels, neural fields, optimizer, training, CUDA or child processes.
Saved W32 arrays/metrics are explicit fixtures, never a learned W544 endpoint.
"""
import argparse
import copy
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W544_quality_contract_v1 as C
from utils import c010_W544_quality_score_v1 as S
from assets import run_c010_W544_quality_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require


def checks(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);results=[]
    def budget():require(time.monotonic()-started<90,'New CPU checks90 seconds')
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,FileNotFoundError,TypeError):results.append(dict(name=name,rejected=True));return
        raise AssertionError('Expected rejection: '+name)
    def passed(name):results.append(dict(name=name,passed=True));budget()
    p=C.build(out/'disabled_fixture_protocol.json');bounded_json(p['protocol_file'],p);require(C.load(p['protocol_file'])==p,'Disabled template roundtrip')
    passed('exact_unbound_W544_template_without_learned_endpoint')
    with patch.object(R,'preflight',side_effect=AssertionError('No resource probe')),patch.object(R,'WindowsJob',side_effect=AssertionError('No owned job')):
        reject('disabled_run_before_resource_or_process',lambda:R.run(p,out/'must_not_exist',None))
    with patch.object(R,'await_release',side_effect=AssertionError('No stage handshake')):
        reject('disabled_stage_before_release',lambda:R.child_stage(p,out/'missing',None,'case'))
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    reject('unbound_restore_before_tensor_or_parent_load',lambda:restore_real_endpoint(p,C.W,budget))
    reject('old_W32_completion_not_continuation',lambda:C.learning_evidence(file_binding(ROOT/'logs/c010_x2_learning_real_20261025T095851Z/actual_run/completion_v1.json')))
    fake=out/'fake_training';fake.mkdir();bounded_json(fake/'completion_v2.json',dict(schema='c010_W32_owned_training_terminal_v2',status='SYNTHETIC_CONTROLLER_ONLY',operation_passed=True,resources_closed=True))
    reject('synthetic_training_cannot_bind_endpoint',lambda:C.bind_learning(p,file_binding(fake/'completion_v2.json'),out/'must_not_bind.json'))
    require(not (out/'must_not_bind.json').exists(),'No publication from synthetic learning')
    # Test the new16-case index and exit join using metadata-only case doubles.
    root=out/'metadata_barrier';root.mkdir();parent=dict(output_dir=str(root),nonce='a'*48)
    pc=copy.deepcopy(p);pc['endpoint']=dict(snapshot=dict(origin='synthetic_fixture',absolute_step=544))
    rows=[];proofs=[]
    for i,task in enumerate(pc['cases']):
        folder=root/f'case_{i:02d}';folder.mkdir();raw=folder/'capture_arrays_v1.npz';raw.write_bytes(b'explicit metadata fixture, not arrays')
        old=pc['historical_cases'][i]['W']
        m=dict(schema='c010_W544_quality_capture_v1',origin='prospective_quality',index=i,scheme=C.W,identity=task['identity'],endpoint_absolute_step=544,restored_absolute_step=32,updates_since_resume=512,
            endpoint_snapshot=pc['endpoint']['snapshot'],fields=1600,AD=0,updates=0,label_payload_reads=0,counts=copy.deepcopy(old['counts']),protection=dict(protected_values_equal=True),build_graph=False,temporary_hooks_removed=True,
            conditions_sha256=old['conditions_sha256'],noise_sha256=old['noise_sha256'],base_sha256=old['base_sha256'],arrays_binding=file_binding(raw))
        bounded_json(folder/'capture_manifest_v1.json',m);rows.append(dict(**m,manifest=m,manifest_binding=file_binding(folder/'capture_manifest_v1.json')))
        proofs.append(dict(index=i,case_nonce=f'{i:048x}',child=dict(pid=i+100,created=i),bindings=[]))
    index=dict(schema='c010_W544_quality_index_v1',origin='prospective_quality',protocol_sha256=C.digest(pc),attempt_nonce=parent['nonce'],cases=rows)
    gen=dict(protocol_sha256=C.digest(pc),attempt_nonce=parent['nonce'],failure=None,completed_cases=16,fields=25600,AD=0,updates=0,label_payload_reads=0,all_states_unchanged=True,
        graph_captures=544,warmup_block_forwards=1632,graph_replay_requests=435200)
    exits=dict(schema='c010_W544_quality_exit_index_v1',protocol_sha256=C.digest(pc),attempt_nonce=parent['nonce'],cases=proofs)
    for name,obj in (('capture_index_v1.json',index),('worker_result_v1.json',gen),('case_exit_index_v1.json',exits)):bounded_json(root/name,obj)
    def barrier(ix=index,gg=gen,ee=exits,bad_exit=None):
        mapping={'capture_index_v1.json':ix,'worker_result_v1.json':gg,'case_exit_index_v1.json':ee};original=C.read
        def read(path):return mapping.get(Path(path).name) if Path(path).name in mapping and Path(path).parent==root else original(path)
        def exited(p,t,i):
            if i==bad_exit:raise ValueError('Synthetic abnormal exit')
            return rows[i],proofs[i],{}
        with patch.object(C,'read',read),patch.object(C,'check_case_exit',exited):return C.label_barrier(pc,parent,root)
    require(barrier()==(index,gen),'Exact16 complete index and exit join');passed('all16_new_metadata_barrier_join_not_actual_process_proof')
    bad=copy.deepcopy(index);bad['cases']=bad['cases'][:-1];reject('partial15_no_label_barrier',lambda:barrier(ix=bad))
    bad=copy.deepcopy(exits);bad['cases'][15]['case_nonce']=bad['cases'][0]['case_nonce'];reject('duplicate_exit_nonce_rejected',lambda:barrier(ee=bad))
    bad=copy.deepcopy(gen);bad['warmup_block_forwards']=1664;reject('wrong_global_graph_count_rejected',lambda:barrier(gg=bad))
    reject('last_case_abnormal_exit_blocks_labels',lambda:barrier(bad_exit=15))
    for name,key,value in (('old32_alias','endpoint_update',32),('wrong544','endpoint_absolute_step',32),('changed_noise','noise_sha256','0'*64)):
        bad=copy.deepcopy(rows[0]);bad[key]=value;reject(name,lambda bad=bad:C.case_check(pc,bad))
    # Native failures keep an interval; no assumption of zero attempted fields.
    require(R.failed_field_accounting(out,15)==dict(attempted_fields_exact=None,attempted_fields_lower_bound=24000,attempted_fields_upper_bound=25600),'New16 stop accounting')
    require(R.failed_field_accounting(out,16)['attempted_fields_exact']==25600,'Whole16 exact count');passed('new16_failure_and_complete_field_accounting')
    token=dict(nonce='b'*48,launch_scope=None)
    with patch.object(C,'admit',lambda *a:None),patch.object(C,'label_barrier',side_effect=ValueError('Incomplete exit barrier')):
        reject('scorer_barrier_before_label_reader_import',lambda:S.score(p,token,out,budget))
    # Run the actual new score/strength body on savedW32 as a declared fixture.
    import numpy as np
    from scipy.spatial.transform import Rotation
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    functions=old_math(np,Rotation);mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    def physical(x):return np.diff(functions['velocity'](functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std))*math.pi/180*15,n=2,axis=0)*15**2
    import math
    oldmetrics={(x['clip'],x['seed']):x for x in C.read(p['saved_W32_metrics_binding']['path'])['cases'] if x['scheme']==C.W}
    fixture_index=dict(cases=[x['W'] for x in p['historical_cases']]);labels=[]
    def load_label(identity):labels.append(identity);return dict(origin='synthetic_fixture_no_target_payload')
    def measure(m,a,l):
        require(l['origin']=='synthetic_fixture_no_target_payload','No GT label')
        row=oldmetrics[m['identity']['clip'],m['identity']['seed']];return dict(baseline=row['baseline'],candidate=row['candidate'])
    def read_arrays(path,np):
        with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in ('reference_committed','candidate_committed')}
    score_root=out/'synthetic_score';score_root.mkdir()
    S.score_body(p,token,score_root,fixture_index,budget,origin='synthetic_fixture',load_label=load_label,measure=measure,read_arrays=read_arrays,physical=physical,np=np)
    saved=C.read(score_root/'quality_decision_v1.json');strength=C.read(score_root/'strength_v1.json');status=C.read(score_root/'scorer_status_v1.json')
    require(len(labels)==16 and status['development_label_payload_reads']==16 and saved['decision']=='SYNTHETIC_NO_QUALITY_ADMISSION'
        and saved['quality_eligible'] is saved['default_promotion'] is False and all(a['incremental_rho']==0 for a in strength['summary']['arms'].values()),'W32 used as fixture must add no effect and earn no real admission')
    passed('full16_score_body_savedW32_fixture_zero_increment_and_no_quality_admission')
    for side,row in strength['summary']['arms'].items():
        require(row['rho']<.005 and not row['meets_necessary_norm_floor'],'Known old weak effect remains weak')
    passed('physical_jerk_original_metric_parity_and_known_weak_effect')
    # Independent fsum reproduces all weighted energies for eight2-seed sources.
    for side,expected in strength['summary']['arms'].items():
        for key in ('E9_energy','W32_energy','W544_energy','correction_energy','incremental_energy'):
            value=math.fsum(math.fsum(r['arms'][side][key] for r in strength['cases'] if r['identity']['clip']==dev['clip'])/2 for dev in p['data']['development'])/8
            require(abs(value-expected[key])<=1e-10+1e-12*abs(value),'Independent source/seed aggregation')
    passed('independent_source_seed_weighted_strength_readback')
    strong=copy.deepcopy(strength['cases'])
    for row in strong:
        for arm in row['arms'].values():arm['correction_energy']=arm['E9_energy']*.01
    strong_summary=S.summarize_strength(strong,p['data']['development']);require(strong_summary['both_arms_meet_necessary_floor'],'Synthetic10percent effect')
    stopped=S.decide(p,C.read(score_root/'paired_metrics_v1.json')['cases'],strong_summary,origin='synthetic_fixture')
    require(stopped['numerical_gate']==saved['numerical_gate'] and stopped['decision']=='SYNTHETIC_NO_QUALITY_ADMISSION','Strength cannot overwrite original costs')
    passed('strong_effect_does_not_override_original_quality_STOP')
    zero=copy.deepcopy(strong)
    for row in zero:
        for arm in row['arms'].values():arm['E9_energy']=0
    zs=S.summarize_strength(zero,p['data']['development']);require(not zs['both_arms_meet_necessary_floor'] and all(a['rho'] is None for a in zs['arms'].values()),'Zero reference undefined, never strong');passed('zero_reference_cannot_pass_strength_floor')
    failure_root=out/'label_failure';failure_root.mkdir();attempts=[]
    def fail_label(identity):
        attempts.append(identity)
        if len(attempts)==2:raise ValueError('Synthetic label I/O failure')
        return dict(origin='synthetic_fixture_no_target_payload')
    reject('label_failure_count_durable',lambda:S.score_body(p,token,failure_root,fixture_index,budget,origin='synthetic_fixture',load_label=fail_label,measure=measure,read_arrays=read_arrays,physical=physical,np=np))
    failed=C.read(failure_root/'scorer_status_v1.json');require(failed['development_label_read_attempts']==2 and failed['completed_label_payload_reads']==1 and failed['development_label_payload_reads'] is None and not (failure_root/'quality_decision_v1.json').exists(),'Uncertain label payload never exact zero or completion');passed('failed_label_read_unknown_count_and_no_publication')
    reject('default_finalizer_rejects_fixture_before_owned_proof',lambda:S.finalize(p,token,score_root))
    fake_life=dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=None,resources_closed=True,remaining_job_PIDs=[],completed_cases=16,completed_fields=25600,attempted_fields_exact=25600)
    original_read=C.read
    with patch.object(C,'admit',lambda *a:None),patch.object(C,'sources',lambda *a:None),patch.object(C,'label_barrier',lambda *a:None),patch.object(C,'read',lambda path:fake_life if Path(path).name=='lifecycle_v1.json' else original_read(path)):
        reject('synthetic_scorer_rejected_even_after_metadata_owner_gate',lambda:S.finalize(p,token,score_root))
    require(not (score_root/'completion_v1.json').exists(),'No synthetic completion')
    C.sources(p);require(not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No models/trainers')
    torch=sys.modules.get('torch');require(torch is None or not torch.cuda.is_initialized(),'No CUDA')
    report=dict(schema='c010_W544_quality_CPU_check_v1',status='NEW_W544_ROUTING_STRENGTH_AND_SCORE_BODY_CPU_PASS_NOT_GPU_ADMISSION',checks=results,check_count=len(results),CPU_seconds=time.monotonic()-started,
        actual_candidate_updates=0,actual_parent_fields=0,actual_AD=0,actual_sampling=0,label_payload_reads=0,child_processes=0,
        synthetic_label_returns=16,synthetic_failure_label_returns=1,savedW32_arrays_used_as_explicit_fixture=True,original_metric_producer_not_rerun=True,
        physical_strength_recomputed=True,full_actual_training_provenance_and_GPU_restore_unvalidated=True,old_process_primitives_reused_not_retested=True,
        source_bindings=[file_binding(ROOT/x) for x in ('utils/c010_W544_quality_contract_v1.py','utils/c010_W544_quality_capture_v1.py','utils/c010_W544_quality_score_v1.py','assets/run_c010_W544_quality_v1.py','assets/verify_c010_W544_quality_v1.py')],queued_actions=[])
    bounded_json(out/'CPU_check_v1.json',report);print(dict(status=report['status'],checks=len(results),seconds=report['CPU_seconds'],actual_labels=0,actual_updates=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();checks(a.out)
