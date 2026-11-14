"""Freeze the new one-shot bridge and test only its metadata seams. Never issue."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']=''
from assets import c010_antithetic_one_shot_bridge_v1 as B
from assets.c010_antithetic_provenance_v1 import proposal_references


class Result(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.passed_ids=[]
    def addSuccess(self,test):super().addSuccess(test);self.passed_ids.append(test.id())


def main():
    paths=B.PATHS
    B.O.require(not paths.activation.exists() and not paths.output.exists(), 'No actual activation or run root')
    paths.prep.mkdir(exist_ok=False)
    refs=proposal_references()
    B.S.save(paths.prep/'provenance_v1.json',refs)
    runtime=[B.binding(p) for p in B.RUNTIME_SOURCES]
    evidence=[B.binding(p) for p in B.PRIOR_EVIDENCE]
    contract=dict(schema='c010_antithetic_one_shot_contract_v1',run_id=paths.run_id,
        output_root=str(paths.output.resolve()),numerical_contract=B.O.disabled_contract(),
        numerical_contract_sha256=B.O.digest(B.O.disabled_contract()),single_attempt=True,
        automatic_retry=False,automatic_resume=False,training_authorized=False,evaluation_authorized=False,
        queue=[],execution_enabled=False,owner_bridge_implemented=True,
        actual_parent_authenticated=False,first_real_cold_path_unverified=True,
        current_request=dict(user_instruction_verbatim='继续推进',action='PREPARE_BRIDGE_ONLY',
            interpretation='Complete the previously proposed bridge while retaining real-run closure; not launch authorization'),
        provenance_binding=B.binding(paths.prep/'provenance_v1.json'),provenance_sha256=B.O.digest(refs),
        runtime_source_bindings=runtime,prior_evidence_bindings=evidence,
        entry_binding=B.binding(ROOT/'assets/c010_antithetic_one_shot_entry_v1.py'))
    B.validate_contract(contract,paths)
    B.S.save(paths.prep/'execution_contract_v1.json',contract)
    # This is a schema example only. It is stored in preparation, disabled, and
    # cannot pass the actual activation gate or act as a permit.
    B.S.save(paths.prep/'inactive_activation_template_v1.json',dict(activation_enabled=False,
        run_id=paths.run_id,scope='PREPARE_BRIDGE_ONLY',training_authorized=False,
        contract_binding=B.binding(paths.prep/'execution_contract_v1.json'),
        provenance_sha256=contract['provenance_sha256'],output_root=contract['output_root'],
        single_attempt=True,automatic_retry=False,issued_at_unix=None,expires_at_unix=None,
        context=dict(user_instruction_verbatim=None,scoped_action=None,
                     expected_counts=dict(model_calls=8,VJPs=8,updates=0),training_authorized=False)))
    test=ROOT/'tests/regression/test_c010_antithetic_one_shot_bridge_v1.py'
    code=[B.binding(Path(__file__)),B.binding(test)]+runtime
    for row in code:compile(Path(row['path']).read_text(encoding='utf-8'),row['path'],'exec')
    started=time.monotonic()
    spec=importlib.util.spec_from_file_location('c010_new_one_shot_bridge_tests',test)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with (paths.prep/'unittest.txt').open('x',encoding='utf-8') as f:
        result=unittest.TextTestRunner(stream=f,verbosity=2,resultclass=Result).run(
            unittest.defaultTestLoader.loadTestsFromModule(module))
    B.O.require(all(B.binding(r['path'])==r for r in code+evidence),'Bound bridge and legacy sources unchanged')
    B.O.require(not paths.activation.exists() and not paths.output.exists() and 'torch' not in sys.modules,
                'No real activation, run or neural imports during preparation')
    receipt=dict(status='PASS_ONE_SHOT_BRIDGE_PREPARED_NOT_ACTIVATED' if result.wasSuccessful() else 'STOP',
        tests_run=result.testsRun,passed=result.passed_ids,
        failures=[dict(test=t.id(),traceback=tb) for t,tb in result.failures],
        errors=[dict(test=t.id(),traceback=tb) for t,tb in result.errors],
        seconds=time.monotonic()-started,source_bindings=code,prior_evidence_bindings=evidence,
        contract_binding=B.binding(paths.prep/'execution_contract_v1.json'),
        provenance_binding=B.binding(paths.prep/'provenance_v1.json'),
        inactive_template_binding=B.binding(paths.prep/'inactive_activation_template_v1.json'),
        actual_activation_exists=False,actual_claims_created=0,real_owners_launched=0,
        actual_research_model_calls=0,actual_research_VJPs=0,optimizer_updates=0,
        research_payload_reads=0,actual_GPU_queries=0,torch_imported=False,
        legacy_tests_rerun=False,synthetic_claim_files_only_in_test_temp=True,queue=[])
    B.S.save(paths.prep/'completion_v1.json',receipt)
    if result.wasSuccessful():B.prepared(paths)
    print(json.dumps(dict(status=receipt['status'],tests=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),activation_created=False,report=str(paths.prep/'completion_v1.json')),ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main())
