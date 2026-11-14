"""Continue only actual new transport integration; previous four checks stay done."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('full_pair_fixture',ROOT/'tests/regression/c010_antithetic_full_pair_integration_v1.py')
H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)


def main():
    out=ROOT/'logs/c010_antithetic_full_pair_integration_CPU_20261107_v2';out.mkdir(exist_ok=False)
    checks=[]
    def done(name):
        checks.append(name)
        with (out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(completed=name))+'\n')
    try:
        records=H.bridge_checks(out,done)
        assert len(checks)==3 and 'torch' not in sys.modules and 'numpy' not in sys.modules
        result=dict(status='PASS_ACTUAL_STDLIB_FULL_BRIDGE_TRANSPORT_ONLY',completed_checks=checks,
            previous_four_pure_controls_rerun=False,old_suites_or_neural_smoke_rerun=False,
            real_stage_workers=4,real_CPU_role_workers=1,
            actual_creation_identity_exits=[r['observed']['exits'] for r in records],
            all_numerical_and_31_role_ledger_values_are_fake=True,fixture_grants_are_separate_schema=True,
            real_training_roles_granted=False,Torch_imported=False,NumPy_imported=False,GPU_queries=0,
            model_calls=0,VJPs=0,updates=0,generation=0,quality_scores=0,
            scientific_attempt_or_formal_claim_started=False,queue=[])
        with (out/'result_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        print(json.dumps(dict(status=result['status'],new_transport_checks=3,real_model_calls=0,real_updates=0)))
    except BaseException:
        with (out/'STOP_v1.json').open('x',encoding='utf-8') as f:json.dump(dict(error=traceback.format_exc(),completed_checks=checks),f,indent=2)
        raise


if __name__=='__main__':main()
