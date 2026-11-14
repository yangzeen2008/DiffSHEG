"""New all16 raw-preflight ordering regression. Synthetic NumPy arrays only."""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import json
import os
import sys
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_E32_quality_contract_v2 as C
from utils import c010_E32_quality_preflight_v2 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require

P=None;OUT=None;NP=None;EVIDENCE={}


def fixture():
    np=NP
    from utils.c010_arm_zero_update_pipeline import _verify_arrays,_numpy_hash
    p=copy.deepcopy(P);p['endpoint']=dict(snapshot=dict(head_sha256='SYNTHETIC_HEAD'),completion_binding=dict(path='SYNTHETIC_ONLY'))
    arrays={name:np.zeros((1,60,192),dtype=np.float32) for name in ('reference_committed','candidate_committed')}
    for i in range(4):
        for kind in ('reference_window','candidate_window','reference_prefix','candidate_prefix','noise_initial','noise_prefix'):arrays[f'{kind}_{i}']=np.zeros((1,34,192),dtype=np.float32)
        for kind in ('reference_mask','candidate_mask'):
            mask=np.zeros((1,34,192),dtype=np.bool_)
            if i:mask[:,:20]=True
            arrays[f'{kind}_{i}']=mask
    protection=_verify_arrays(arrays,np)
    noise=[{key:_numpy_hash(arrays[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
    noise_sha=hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifests=[];captures=[];cached=[];data=[]
    for t in p['cases']:
        i=t['index'];identity=t['identity']
        captures.append(dict(schema='c010_E32_fixed32_quality_case_v1',index=i,identity=identity,endpoint_update=32,head_sha256='SYNTHETIC_HEAD',learning_completion_binding=p['endpoint']['completion_binding'],actual_fields=1600,AD=0,updates=0,label_payload_reads=0,
            component_manifest_binding=dict(path=f'SYNTHETIC_MANIFEST_{i}'),arrays_binding=dict(path=f'SYNTHETIC_ARRAYS_{i}')))
        manifests.append(dict(schema='c010_arm_zero_update_capture_v1',status='COMPLETE_ZERO_UPDATE_CAPTURE',origin='synthetic_fixture',identity=identity,residual_sha256='SYNTHETIC_HEAD',endpoint_update=None,
            residual_training_lineage='NOT_OBSERVED_BY_CAPTURE',optimizer_updates=0,backward_calls=0,build_graph=False,temporary_hooks_removed=True,attempted_field_calls=dict(reference=800,candidate=800),
            executor_counts=dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080),recomputed_protection=protection,noise_sha256=noise_sha,conditions_sha256='c'*64))
        cached.append(dict(clip=identity['clip'],seed=identity['seed'],baseline=dict(conditions_sha256='c'*64,noise_sha256=noise_sha)))
        data.append({k:v.copy() for k,v in arrays.items()})
    return p,dict(cases=captures),manifests,data,cached


def preflight(f,on_failure=lambda report:None):
    p,index,manifests,arrays,cached=f
    return Q.preflight_all(p,index,cached,read_manifest=lambda m:manifests[m['index']],read_arrays=lambda m:arrays[m['index']],np=NP,check=lambda:None,origin='synthetic_fixture',on_failure=on_failure)


class NewPrelabel(unittest.TestCase):
    def test_complete_synthetic_raw_preflight(self):
        r=preflight(fixture());self.assertEqual(r['validated_cases'],16);self.assertEqual(r['label_payload_reads'],0)
        self.assertEqual(r['status'],'SYNTHETIC_RAW_PREFLIGHT_TEST_ONLY');self.assertFalse(r['metrics_computed'])
    def test_late_case_faults_stop_before_any_label(self):
        for kind in ('history','noise','mask','commit','head','status','conditions'):
            with self.subTest(kind=kind):
                f=fixture();p,i,raw,arrays,cached=f
                if kind=='history':arrays[15]['candidate_prefix_3'][0,0,0]=1
                elif kind=='noise':arrays[15]['noise_initial_3'][0,0,0]=1
                elif kind=='mask':arrays[15]['candidate_mask_1'][0,0,0]=False
                elif kind=='commit':arrays[15]['candidate_committed'][0,59,p['arm_coordinates'][0]]=1
                elif kind=='head':raw[15]['residual_sha256']='OLD_C32'
                elif kind=='status':raw[15]['status']='CAPTURE_RUNTIME_STOP'
                else:raw[15]['conditions_sha256']='0'*64
                reports=[]
                with self.assertRaises(ValueError):preflight(f,reports.append)
                self.assertEqual(reports[0]['validated_cases'],15);self.assertEqual(reports[0]['label_payload_reads'],0)
    def test_partial_or_duplicate_capture_index(self):
        for kind in ('missing','duplicate'):
            f=fixture()
            if kind=='missing':f[1]['cases'].pop()
            else:f[1]['cases'][-1]=copy.deepcopy(f[1]['cases'][0])
            with self.assertRaises(ValueError):preflight(f)
    def test_fixture_origin_cannot_claim_real_raw_acceptance(self):
        p,i,raw,arrays,cached=fixture()
        with self.assertRaises(ValueError):Q.verify_capture(p,i['cases'][0],raw[0],arrays[0],cached[0],NP,origin='prospective_quality')
    def test_actual_score_order_rejects_last_history_before_reader(self):
        from utils import c010_arm_zero_update_pipeline as Raw
        from utils import c010_es_bound_inputs as Inputs
        p,index,manifests,arrays,cached=fixture();arrays[15]['candidate_prefix_3'][0,0,0]=1
        folder=OUT/'late_history_score_order';folder.mkdir()
        def read(path):
            text=str(path)
            if text==p['C32_metrics_binding']['path']:return dict(cases=cached)
            return manifests[int(text.rsplit('_',1)[1])]
        original=Q.preflight_all
        def fixture_preflight(*args,**kwargs):
            kwargs['origin']='synthetic_fixture';return original(*args,**kwargs)
        with patch.object(C,'label_barrier',return_value=(index,[])),patch.object(C,'read',side_effect=read),\
             patch.object(Raw,'_read_capture_arrays',side_effect=lambda path,np:arrays[int(str(path).rsplit('_',1)[1])]) as reads,\
             patch.object(Inputs,'BoundInputs',side_effect=AssertionError('Label reader constructed too soon')) as label_reader,\
             patch.object(NP,'load',side_effect=AssertionError('Normalization or label array loaded before raw preflight')) as load,\
             patch.object(Q,'preflight_all',side_effect=fixture_preflight):
            with self.assertRaisesRegex(ValueError,'Own committed10:30 history mismatch'):Q.score(p,dict(output_dir=str(folder.resolve()),nonce='SYNTHETIC_ONLY'),folder,lambda:None)
            self.assertEqual(reads.call_count,16);label_reader.assert_not_called();load.assert_not_called()
        r=C.read(folder/'raw_preflight_failure_v2.json');self.assertEqual(r['origin'],'synthetic_fixture');self.assertEqual(r['validated_cases'],15)
        EVIDENCE['late_case_15_array_reads']=16;EVIDENCE['label_reader_constructions']=0;EVIDENCE['normalization_loads_before_failure']=0
    def test_physical_and_quality_helpers_are_unchanged(self):
        from utils import c010_E32_quality_pipeline_v1 as Old
        for name in ('generate','strength_case','summarize_strength','decide'):self.assertIs(getattr(Q,name),getattr(Old,name))
    def test_static_old_and_new_label_order(self):
        old=ast.parse((ROOT/'utils/c010_E32_quality_pipeline_v1.py').read_text('utf8'));new=ast.parse((ROOT/'utils/c010_E32_quality_preflight_v2.py').read_text('utf8'))
        def calls(tree,name):
            body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='score')
            return [n.lineno for n in ast.walk(body) if isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id==name) or (isinstance(n.func,ast.Attribute) and n.func.attr==name))]
        self.assertLess(min(calls(old,'development_label')),min(calls(old,'measure_capture')))
        self.assertLess(min(calls(new,'preflight_all')),min(calls(new,'BoundInputs')))
        self.assertLess(min(calls(new,'verify_capture')),min(calls(new,'development_label')))
        EVIDENCE['old_label_before_full_raw_verifier']=True;EVIDENCE['new_all16_preflight_before_BoundInputs']=True


def main():
    global P,OUT,NP
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    OUT=a.out;start=time.monotonic()
    import numpy as np
    NP=np;P=C.build(a.out/'never_enabled_quality_v2.json')
    with (a.out/'test_report.txt').open('x',encoding='utf8') as f:r=unittest.TextTestRunner(stream=f,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NewPrelabel))
    require(r.wasSuccessful(),'New pre-label raw checks failed;report retained')
    torch=sys.modules.get('torch');require(torch is None or not torch.cuda.is_initialized(),'No CUDA in synthetic raw verification')
    result=dict(status='NEW_ALL16_PRELABEL_RAW_PREFLIGHT_AND_LATE_HISTORY_FAULT_PASS',tests=r.testsRun,evidence=EVIDENCE,
        CPU_seconds=time.monotonic()-start,new_model_fields=0,AD=0,updates=0,optimizer_instances=0,
        real_motion_checkpoint_statistics_or_label_payload_reads=0,synthetic_NumPy_capture_arrays_only=True,
        old_controller_or_quality_suites_rerun=0,CUDA_initialized=False,
        bindings=[file_binding(ROOT/f) for f in C.FILES]+[file_binding(__file__)],queued_actions=[])
    bounded_json(a.out/'CPU_result_v2.json',result);print(json.dumps(result))


if __name__=='__main__':main()
