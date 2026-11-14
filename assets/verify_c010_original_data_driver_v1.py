"""New source-join fault fixtures and C/E integer schedule checks only.

No old graph suite, field sampler, tensors, models, Adam, process fixture or
quality evaluator. Real16-window join is recorded separately, not repeated.
"""
from pathlib import Path
import argparse
import copy
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_original_source_adapter import join_arrays
from utils.c010_original_endpoint_driver import (C,E,RECIPES,tasks,Ledger,rehearse,
    drive_preparation,endpoint_label_callback)
from utils.c010_es_owned_process import file_binding


def main(out):
    import numpy as np
    out=out.resolve();out.mkdir(exist_ok=False)
    base=ROOT/'logs/c010_original_endpoint_data_driver_20261025'
    p=json.loads((base/'original_endpoint_preparation_v1.json').read_text('utf8'))
    real=json.loads((base/'input_join_v1.json').read_text('utf8'))
    for b in p['source_bindings']:assert file_binding(b['path'])==b
    assert file_binding(base/'input_join_v1.json')==p['input_join_binding']
    assert real['materialized_selected_original_rows']==16 and len(real['source_receipts'])==4
    assert all(r['conditions_exact_equal'] and r['endpoint_commits_exact_equal'] and r['raw_statistics_exact_equal']
               for r in real['source_receipts'])
    tests=[]
    def passed(name,**evidence):tests.append(dict(name=name,passed=True,**evidence))
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,TypeError) as exc:passed(name,rejection=str(exc));return
        raise AssertionError('Missing rejection: '+name)
    passed('actual16_window_join_receipt_bound_without_reopening_bank')
    row=dict(clip='fixture_only',source_speaker_id=1,speaker_bank_value=0,window_indices=[0,1,2,3],noise_seed=111)
    truth=np.arange(64*192,dtype=np.float32).reshape(64,192)*np.float32(.00001)
    selected=dict(motion=np.stack([truth[10*i:10*i+34] for i in range(4)]),
        aud_feat=np.zeros((4,34,128),dtype=np.float32),pretrain_aud_feat=np.zeros((4,34,1024),dtype=np.float32),
        id=np.zeros((4,1),dtype=np.int32),sem=np.ones((4,34),dtype=np.float32))
    stats=dict(aa_mean=np.zeros(141,dtype=np.float32),aa_std=np.full(141,.005,dtype=np.float32),
        face_mean=np.zeros(51,dtype=np.float32),face_std=np.ones(51,dtype=np.float32))
    features=dict(indices=np.array([0,1,2,3],dtype=np.int64),audio_emb=selected['aud_feat'][:,None],
        pretrain_aud_feat=selected['pretrain_aud_feat'][:,None],person_id=np.eye(30,dtype=np.float32)[selected['id'][:,0]][:,None],
        length=np.full((4,1),34,dtype=np.int64))
    target=np.concatenate([selected['motion'][0,:30]]+[m[20:30] for m in selected['motion'][1:]])
    lab=dict(schema='c010_arm_zero_update_labels_v1',origin='prospective_capture',identity={
        k:row[k] for k in ('clip','source_speaker_id','window_indices')},target=target.tolist(),
        statistics={k:v.tolist() for k,v in stats.items()})
    lab['identity']['seed']=111
    source=join_arrays(row,selected,stats,features,lab)
    assert np.all(source.statistics['aa_std']==np.float32(.01)) and np.all(stats['aa_std']==np.float32(.005))
    assert 'target' not in source.conditions and 'sem' not in source.conditions
    assert not source.motion.flags.writeable and not source.semantic.flags.writeable
    passed('joined_original_labels_separate_from_condition_only_arguments')
    passed('effective_AA_floor_explicit_without_rewriting_raw_statistics')
    bad=copy.deepcopy(features);bad['pretrain_aud_feat'][0,0,0,0]=1
    reject('different_HuBERT_export_rejected',lambda:join_arrays(row,selected,stats,bad,lab))
    bad=copy.deepcopy(lab);bad['target'][0][0]+=1
    reject('different_endpoint_target_rejected',lambda:join_arrays(row,selected,stats,features,bad))
    bad=copy.deepcopy(selected);bad['sem'][0,0]=np.nan
    reject('nonfinite_sem_rejected_without_fallback',lambda:join_arrays(row,bad,stats,features,lab))
    bad=copy.deepcopy(selected);del bad['sem']
    reject('missing_sem_rejected_without_zero_fill',lambda:join_arrays(row,bad,stats,features,lab))
    bad=copy.deepcopy(lab);bad['statistics']['face_std'][0]=2
    reject('different_original_expression_statistics_rejected',lambda:join_arrays(row,selected,stats,features,bad))
    bad=copy.deepcopy(selected);bad['motion'][1,0,0]+=1
    reject('broken_original_overlap_rejected',lambda:join_arrays(row,bad,stats,features,lab))
    reject('readonly_joined_target_cannot_be_changed_in_place',lambda:source.motion.__setitem__((0,0,0),99))
    schedule=tasks(p);r=rehearse(p)
    assert r['failure'] is None and r['cleanup_callback_called']
    assert r['simulated_fields']==153824 and r['simulated_updates']==r['simulated_update_attempts']==dict.fromkeys(RECIPES,8)
    assert [(t.recipe,t.step) for t in schedule if t.kind=='reset']==[(C,0),(E,0)]
    assert all(t.step==8 for t in schedule if t.kind=='restore_endpoint')
    cost={recipe:sum(t.field_cap for t in schedule if t.recipe==recipe and t.kind.endswith('_update')) for recipe in RECIPES}
    assert cost=={C:64,E:38400}
    passed('whole_C_E_schedule_keeps8_updates_and_separate64_vs38400_update_calls',simulated_fields=153824)
    assert sum(t.field_cap for t in schedule if t.phase=='shared')==12832
    assert len([t for t in schedule if t.kind=='original_monitor'])==20
    assert len([t for t in schedule if t.kind=='endpoint_monitor'])==20
    passed('shared_zero_and_each4_8_both_objectives_monitored_without_new_zero_bank')
    training={s for t in schedule if t.kind=='original_update' for s in t.seeds}
    monitoring={s for t in schedule if t.kind=='original_monitor' for s in t.seeds}
    es_training={t.seeds[0] for t in schedule if t.kind=='endpoint_update'}
    es_monitoring={t.seeds[0] for t in schedule if t.kind=='endpoint_monitor'}
    assert len(training)==64 and len(monitoring)==32 and len(es_training)==8 and len(es_monitoring)==4
    assert not training&monitoring and not es_training&es_monitoring
    assert len(training|monitoring|es_training|es_monitoring)==108
    passed('training_and_fixed_monitor_seed_roles_disjoint_before_any_sampling')
    fail=next(t for t in schedule if t.recipe==E and t.kind=='endpoint_update' and t.step==3)
    partial=rehearse(p,fail_at=fail.index)
    assert partial['failure'] and partial['cleanup_callback_called'] and partial['simulated_updates']=={C:8,E:2}
    assert len(partial['completed'])==fail.index and not any(t['kind']=='development' for t in partial['completed'])
    passed('new_E_failure_preserves_C_and_partial_E_without_retry_or_development')
    clock=[0.]
    l=Ledger(p,deadline=1.,phase_seconds={t.phase:1. for t in schedule},clock=lambda:clock[0])
    first=next(t for t in schedule if t.kind=='original_update')
    for t in schedule[:first.index]:
        l.begin(t)
        for _ in range(t.field_cap):l.field()
        l.finish()
    l.begin(first)
    for _ in range(8):l.field()
    total=l.total
    reject('original_control_ninth_field_rejected_before_counter_increment',l.field)
    assert l.total==total
    l.before_update()
    reject('duplicate_optimizer_preflight_rejected',l.before_update)
    clock[0]=2.;l.updated()
    assert l.updates[C]==l.update_attempts[C]==1
    reject('deadline_after_committed_step_stops_without_erasing_actual_update_count',l.finish)
    passed('committed_update_and_attempts_are_distinct_from_later_deadline_failure')
    class Bomb:
        def __getattr__(self,name):raise AssertionError('Disabled driver touched backend')
    reject('public_preparation_driver_never_runs_backend',lambda:drive_preparation(p,Bomb()))
    reject('missing_new_runtime_limits_not_replaced_by_old_permit',lambda:Ledger(p,deadline=1.,phase_seconds={}))
    class Inputs:
        reads=0
        def _label(self,row,identity):self.reads+=1;return dict(identity=identity)
    from types import SimpleNamespace
    task=next(t for t in schedule if t.kind=='endpoint_update');ledger=SimpleNamespace(active=task,active_calls=3199)
    inputs=Inputs();callback=endpoint_label_callback(inputs,p['data']['train'][task.source_index],task,ledger)
    reject('ES_callback_before_both_returns_count_rejected',callback);assert inputs.reads==0
    ledger.active_calls=3200;callback();assert inputs.reads==1
    reject('ES_callback_read_once_only',callback)
    reject('original_control_task_cannot_use_ES_delayed_label_role',lambda:
        endpoint_label_callback(inputs,p['data']['train'][0],first,ledger))
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    for b in p['source_bindings']:assert file_binding(b['path'])==b
    result=dict(status='ORIGINAL_DATA_JOIN_AND_UNEQUAL_COST_DRIVER_NEW_CHECKS_PASS_EXECUTION_DISABLED',
        passed=len(tests),tests=tests,code_bindings=[file_binding(ROOT/'utils/c010_original_source_adapter.py'),
            file_binding(ROOT/'utils/c010_original_endpoint_driver.py'),file_binding(Path(__file__))],
        preparation_binding=file_binding(base/'original_endpoint_preparation_v1.json'),input_join_binding=file_binding(base/'input_join_v1.json'),
        whole_schedule_fixture=r,partial_schedule_fixture=partial,actual_model_calls=0,actual_autodiff_calls=0,
        actual_optimizer_instances=0,actual_optimizer_updates=0,new_generated_motion=0,
        real_input_join_not_reexecuted_by_this_suite=True,old_suites_rerun=False,
        new_supplied_backend_optimizer_path_executed=False,execution_enabled=False,execution_ready=False,queued_actions=[])
    with (out/'offline_review_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],passed=len(tests),simulated_fields=153824,model_calls=0,optimizer_updates=0),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'logs/c010_original_endpoint_data_driver_20261025/new_checks')
    main(p.parse_args().out)
