"""New E32 quality source/label barriers and comparison wiring; JSON only."""
from pathlib import Path
import argparse
import copy
import json
import sys
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_E32_quality_contract_v1 as C
from utils import c010_E32_quality_pipeline_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require

P=None;OUT=None;CACHE=None


def endpoint_fixture():
    identity=dict(protocol_sha256='fixture_protocol_only',attempt_nonce='fixture_nonce_only')
    snaps=[dict(step=i,head_sha256='SYNTHETIC_HEAD_'+str(i),binding=dict(path='SYNTHETIC_NOT_A_FILE',bytes=0,sha256='0'*64)) for i in range(33)]
    c=dict(schema='c010_E32_learning_completion_v1',status='E32_LEARNING_COMPLETE_NOT_QUALITY_OR_SUFFICIENCY',fields=166432,AD=32,updates=32,resources_closed=True,quality_evaluated=False,**identity)
    w=dict(schema='c010_E32_worker_v1',origin='synthetic_fixture',status='E32_LEARNING_COMPLETE_NOT_QUALITY',failure=None,fields=166432,AD_attempts=32,AD_completed=32,updates=32,ES_label_payload_reads=36,pending_AD=None,pending_update=None,
        completed_tasks=[x['index'] for x in C.T.tasks()],snapshots=snaps,gradient_traces=[dict(step=i) for i in range(1,33)],quality_evaluated=False,**identity)
    r=dict(readback_version=2,status='SYNTHETIC_ROUNDOFF_READBACK_TEST_ONLY',origin='synthetic_fixture',snapshots=33,gradient_traces=32,independent_block_steps=128,quality_evaluated=False,**identity)
    e=dict(status='EXACT_E8_HEAD_REPLAY_PASS',new_snapshot=snaps[8],tolerance=0,Adam_reset_at8=False)
    life=dict(failure=None,resources_closed=True,remaining_job_PIDs=[],**identity)
    return dict(completion=c,worker=w,readback=r,replay=e,lifecycle=life)


def generation_fixture():
    p=copy.deepcopy(P);p['endpoint']=dict(snapshot=dict(head_sha256='SYNTHETIC_E32_HEAD'),completion_binding=dict(path='SYNTHETIC_ONLY'))
    rows=[dict(schema='c010_E32_fixed32_quality_case_v1',index=t['index'],identity=t['identity'],endpoint_update=32,head_sha256='SYNTHETIC_E32_HEAD',learning_completion_binding=p['endpoint']['completion_binding'],actual_fields=1600,AD=0,updates=0,label_payload_reads=0) for t in p['cases']]
    index=dict(schema='c010_E32_quality_index_v1',origin='prospective_quality',protocol_sha256=C.digest(p),attempt_nonce='fixture_nonce',cases=rows)
    generation=dict(schema='c010_E32_quality_generation_v1',protocol_sha256=C.digest(p),attempt_nonce='fixture_nonce',failure=None,actual_fields=25600,completed_cases=16,AD=0,updates=0,label_payload_reads=0,states_unchanged=True,peak_GPU_allocated_bytes=0,peak_GPU_reserved_bytes=0)
    return p,index,generation


def metric_fixture(improve=True):
    rows=[]
    for old in CACHE:
        candidate=copy.deepcopy(old['baseline'])
        if improve:
            for group in ('native173','segment_errors','world_hand_errors'):
                candidate[group]={k:.64*v for k,v in candidate[group].items()}
            for values in candidate['self_motion'].values():values['prediction_energy']*=.64
        candidate['capture_sha256']='f'*64
        rows.append(dict(schema='c010_E32_quality_row_v1',origin='synthetic_fixture',endpoint_update=32,protected_values_equal=True,
            **{k:old[k] for k in ('clip','source_speaker_id','window_indices','seed')},baseline=copy.deepcopy(old['baseline']),candidate=candidate))
    return rows


class NewQuality(unittest.TestCase):
    def test_disabled_unbound_template(self):
        self.assertIsNone(P['endpoint'])
        with self.assertRaisesRegex(ValueError,'disabled before'):C.admit(P,dict(path='DO_NOT_READ'))
        with self.assertRaisesRegex(ValueError,'Completed bound'):C.admit(dict(P,execution_enabled=True,execution_ready=True),None)
    def test_synthetic_endpoint_never_actual_admission(self):
        r=C.endpoint_metadata(endpoint_fixture(),origin='synthetic_fixture')
        self.assertEqual(r['status'],'SYNTHETIC_ENDPOINT_METADATA_TEST_ONLY')
        with self.assertRaises(ValueError):C.endpoint_metadata(endpoint_fixture(),origin='prospective_learning')
    def test_actual_C32_archive_refused_by_completion_identity(self):
        folder=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z/actual_run'
        with self.assertRaisesRegex(ValueError,'Completed E32 identity before'):C.bind_endpoint(folder)
    def test_wrong_or_incomplete_learning_rejected(self):
        modifications=[('completion','schema','c010_C32_completion_v1'),('completion','updates',8),('worker','updates',31),('readback','readback_version',1),('readback','independent_block_steps',124),('worker','pending_update',32),('replay','tolerance',1e-8),('lifecycle','remaining_job_PIDs',[1])]
        for key,field,value in modifications:
            with self.subTest(field=field):
                x=endpoint_fixture();x[key][field]=value
                with self.assertRaises(ValueError):C.endpoint_metadata(x,origin='synthetic_fixture')
    def test_complete_logical_generation(self):
        p,i,g=generation_fixture();C.generation_metadata(p,i,g,'fixture_nonce')
    def test_partial_duplicate_or_labelled_generation_rejected(self):
        for kind in ('missing','duplicate','wrong_head','E8','AD','label','bool_count','GPU_peak'):
            with self.subTest(kind=kind):
                p,i,g=generation_fixture()
                if kind=='missing':i['cases'].pop()
                elif kind=='duplicate':i['cases'][-1]=copy.deepcopy(i['cases'][0])
                elif kind=='wrong_head':i['cases'][0]['head_sha256']='old_C32'
                elif kind=='E8':i['cases'][0]['endpoint_update']=8
                elif kind=='AD':g['AD']=1
                elif kind=='label':g['label_payload_reads']=1
                elif kind=='bool_count':g['updates']=False
                else:g['peak_GPU_allocated_bytes']=p['limits']['GPU_allocated_bytes']+1
                with self.assertRaises(ValueError):C.generation_metadata(p,i,g,'fixture_nonce')
    def test_label_reader_not_created_before_barrier(self):
        from utils import c010_es_bound_inputs as Inputs
        folder=OUT/'missing_generation';folder.mkdir()
        with patch.object(Inputs,'BoundInputs',side_effect=AssertionError('Reader created too soon')) as constructor:
            with self.assertRaises(FileNotFoundError):Q.score(P,dict(output_dir=str(folder.resolve()),nonce='fixture'),folder,lambda:None)
            constructor.assert_not_called()
    def test_original_rules_and_synthetic_origin(self):
        from utils.c010_es_control_evaluation import _costs,_core
        rows=metric_fixture();strength=dict(both_arms_meet_necessary_floor=True)
        result=Q.decide(rows,CACHE,P['data']['development'],strength,origin='synthetic_fixture')
        indexed={(r['clip'],r['seed']):r for r in rows};clips=[r['clip'] for r in P['data']['development']];seeds={r['clip']:r['noise_seeds'] for r in P['data']['development']}
        reg,diff=_costs(indexed,'baseline','candidate')
        self.assertEqual(result['regressions'],reg);self.assertEqual(result['all_cost_differences'],diff);self.assertEqual(result['core'],_core(indexed,clips,seeds))
        self.assertEqual(result['decision'],'SYNTHETIC_NO_QUALITY_ADMISSION');self.assertFalse(result['default_promotion'])
    def test_weak_and_local_regression_not_hidden(self):
        rows=metric_fixture(False);out=Q.decide(rows,CACHE,P['data']['development'],dict(both_arms_meet_necessary_floor=False),origin='synthetic_fixture')
        self.assertEqual(out['interpretation'],'WEAK_EFFECT_FAILURE_INCONCLUSIVE')
        rows=metric_fixture();key=next(iter(rows[0]['candidate']['native173']));rows[0]['candidate']['native173'][key]=rows[0]['baseline']['native173'][key]+1e-5
        out=Q.decide(rows,CACHE,P['data']['development'],dict(both_arms_meet_necessary_floor=True),origin='synthetic_fixture')
        self.assertEqual(out['numerical_gate'],'REGRESSION_STOP');self.assertTrue(out['regressions'])
    def test_wrong_pair_or_target_rejected(self):
        for kind in ('seed','target','window'):
            rows=metric_fixture()
            if kind=='seed':rows[0]['seed']=0
            elif kind=='target':rows[0]['candidate']['target_sha256']='0'*64
            else:rows[0]['window_indices']=[0,1,2,3]
            with self.assertRaises(ValueError):Q.decide(rows,CACHE,P['data']['development'],dict(both_arms_meet_necessary_floor=True),origin='synthetic_fixture')
    def test_strength_zero_reference_is_not_strong(self):
        rows=[dict(identity=t['identity'],arms={side:dict(E9_energy=0,C32_energy=0,E32_energy=1,correction_energy=1,incremental_energy=1) for side in ('left_arm','right_arm')}) for t in P['cases']]
        out=Q.summarize_strength(rows,P['data']['development']);self.assertFalse(out['both_arms_meet_necessary_floor']);self.assertIsNone(out['arms']['left_arm']['rho'])


def main():
    global P,OUT,CACHE
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    OUT=a.out;start=time.monotonic();P=C.build(a.out/'never_enabled_quality.json');CACHE=C.read(P['C32_metrics_binding']['path'])['cases']
    with (a.out/'test_report.txt').open('x',encoding='utf8') as f:r=unittest.TextTestRunner(stream=f,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NewQuality))
    require(r.wasSuccessful(),'New E32 quality checks failed;report retained')
    require('torch' not in sys.modules,'No tensor/model library in new quality fixtures')
    result=dict(status='NEW_E32_ENDPOINT_BARRIER_AND_COMPARISON_WIRING_PASS_NOT_ACTUAL_QUALITY',tests=r.testsRun,CPU_seconds=time.monotonic()-start,
        model_fields=0,AD=0,updates=0,optimizer_instances=0,real_motion_checkpoint_or_label_payload_reads=0,
        saved_C32_metric_JSON_used_as_fixture_template=True,synthetic_fixtures_are_not_physical_measurements=True,old_interface_or_quality_suites_rerun=0,
        bindings=[file_binding(ROOT/f) for f in C.FILES]+[file_binding(__file__),P['C32_metrics_binding']],queued_actions=[])
    bounded_json(a.out/'CPU_result_v1.json',result);print(json.dumps(result))


if __name__=='__main__':main()
