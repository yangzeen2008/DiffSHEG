"""Only the new full-training mutation targets; no filesystem audit installed."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('full_scope_fixture', ROOT/'tests/regression/c010_antithetic_full_training_scope_v1.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
from assets.c010_antithetic_full_training_services_v1 import FullTrainingIO


def main():
    out = ROOT/'logs/c010_antithetic_full_training_scope_CPU_20261107_v1'
    lease, _, _, _ = fixture.lease_fixture(out, lambda:1500.)
    policy = FullTrainingIO(lease, fixture_only=True)
    valid = out/'evidence/learning/I/e010.tar'
    policy._mutation('os.rename', [(Path(str(valid)+'.partial'),None),(valid,None)])
    forbidden = [out/'evidence/learning/I/e015.tar',out/'evidence/learning/AT/e010.tar',
                 out/'extra.npy',out/'captures/extra.json']
    for target in forbidden:
        fixture.rejected(lambda target=target:policy._mutation('os.rename',[(out/'metadata.tmp',None),(target,None)]))
    policy.sealed.add(valid.resolve())
    for event in ('os.rename','os.remove','os.truncate','os.utime'):
        fixture.rejected(lambda event=event:policy._mutation(event,[(valid,None)]))
    assert 'torch' not in sys.modules
    result = dict(status='PASS_NEW_EXACT_MUTATION_TARGET_DELTA_CPU_ONLY',check_groups=1,
        exact_partial_publication_allowed=True,forbidden_targets_denied=4,sealed_mutations_denied=4,
        audit_installed=False,real_mutations=0,previous_seven_groups_rerun=False,
        Torch_imported=False,real_model_calls=0,real_VJPs=0,real_updates=0,processes_launched=0)
    path=out/'mutation_delta_v1.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
