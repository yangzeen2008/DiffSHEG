"""New provenance/telemetry/independent-supervisor tests only, without torch."""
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


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Result(unittest.TextTestResult):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.passed_ids=[]
    def addSuccess(self,test):super().addSuccess(test);self.passed_ids.append(test.id())


def main():
    out=Path(sys.argv[1]).resolve()
    if out.parent != ROOT/'logs' or not out.name.startswith('c010_antithetic_control_CPU_'):
        raise ValueError('Dedicated new no-model control output required')
    out.mkdir(exist_ok=False)
    names=['assets/c010_antithetic_provenance_v1.py','assets/c010_antithetic_resources_v1.py',
        'assets/c010_antithetic_supervisor_v1.py','assets/c010_antithetic_owned_worker_v1.py',
        'assets/c010_antithetic_control_fixture_v1.py','tests/regression/test_c010_antithetic_ownership_v1.py',
        'assets/check_c010_antithetic_ownership_v1.py','assets/c010_antithetic_observer_v1.py',
        'assets/c010_antithetic_nine_term_adapter_v1.py','assets/c010_antithetic_components_v1.py',
        'assets/c010_owned_runtime_control_v5.py','assets/c010_c7_archive_namespace_v1.py',
        'assets/c010_c7_readonly_training_state_v1.py','assets/c010_owned_dependency_io_v1.py',
        'utils/c010_auxiliary_bundle_real_backend_v1.py']
    before={name:sha(ROOT/name) for name in names}
    for name in names[:7]:compile((ROOT/name).read_text(encoding='utf-8'),name,'exec')
    started=time.monotonic()
    spec=importlib.util.spec_from_file_location('c010_new_ownership_fixtures',ROOT/names[5])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    prior=None
    if len(sys.argv) == 4 and sys.argv[2] == '--resume-controls':
        prior_path=Path(sys.argv[3]).resolve()
        prior=json.loads(prior_path.read_text(encoding='utf-8'))
        if prior['new_unit_tests'] != 9 or prior['failures'] or prior['errors']:
            raise ValueError('Reuse only the completed nine-unit check report; failed controls remain STOP')
        suite=unittest.TestSuite([module.ProvenanceTests('test_role_identity_contract_and_root_are_current'),
                                 module.ProvenanceTests('test_registered_launcher_chain_is_exact_and_cannot_substitute_pid')])
        reused=dict(path=str(prior_path),sha256=sha(prior_path),passed_unit_tests=prior['passed_unit_tests'],
                    scope='Retain prior unit evidence; rerun only affected role check plus new launcher-chain case')
    else:
        suite=unittest.defaultTestLoader.loadTestsFromModule(module);reused=None
    with (out/'unittest.txt').open('x',encoding='utf-8') as f:
        result=unittest.TextTestRunner(stream=f,verbosity=2,resultclass=Result).run(suite)
    refs=module.P.proposal_references()
    module.S.save(out/'provenance_proposal_v1.json',dict(proposal=refs,proposal_sha256=module.O.digest(refs),
        payloads_opened=False,actual_parent_authenticated=False))
    controls=[]
    if result.wasSuccessful():
        fixture_sha=sha(module.S.FIXTURE)
        for mode in ('normal','stall','descendant'):
            row=module.S.run_control_fixture(out/mode,mode,fixture_sha256=fixture_sha)
            expected='PASS_SYNTHETIC_CONTROL_ONLY' if mode == 'normal' else 'STOP'
            passed=(row['status']==expected and row['exits']['all_recorded_owned_identities_exited']
                    and (mode == 'normal' or row['stop_reason']=='ACTIVE_DEADLINE')
                    and (mode != 'descendant' or row['exits']['recorded_identities'] >= 2))
            controls.append(dict(mode=mode,passed=passed,owner_result=row))
    after={name:sha(ROOT/name) for name in names}
    receipt=dict(schema='c010_antithetic_ownership_new_fixture_v1',
        status='PASS' if result.wasSuccessful() and len(controls)==3 and all(c['passed'] for c in controls)
                         and before==after and 'torch' not in sys.modules else 'STOP',
        new_unit_tests=result.testsRun,passed_unit_tests=result.passed_ids,
        retained_prior_unit_report=reused,
        failures=[dict(test=t.id(),traceback=tb) for t,tb in result.failures],
        errors=[dict(test=t.id(),traceback=tb) for t,tb in result.errors],
        control_scenarios=controls,source_sha256_before=before,source_sha256_after=after,
        source_bindings_unchanged=before==after,seconds=time.monotonic()-started,
        torch_imported='torch' in sys.modules,actual_GPU_queries=0,
        readonly_host_and_disk_metrics_sampled=True,research_payload_reads=0,
        actual_research_model_calls=0,actual_research_VJPs=0,optimizer_instances=0,
        optimizer_updates=0,new_generation=0,new_quality_scores=0,
        real_owner_activated=False,real_cold_restore_executed=False,real_parent_authenticated=False,
        permits_created=0,real_claims_created=0,old_suites_rerun=False,queue=[])
    module.S.save(out/'fixture_result_v1.json',receipt)
    print(json.dumps(dict(status=receipt['status'],new_unit_tests=result.testsRun,
        control_scenarios=len(controls),control_passes=sum(c['passed'] for c in controls),
        report=str(out/'fixture_result_v1.json'),torch_imported=receipt['torch_imported']),ensure_ascii=False))
    return 0 if receipt['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
