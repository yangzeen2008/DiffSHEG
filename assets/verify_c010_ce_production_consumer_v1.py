"""New consumer checks against saved synthetic production completions only."""
from pathlib import Path
import argparse
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract
from utils.c010_ce_production_consumer import audit_completion
from utils.c010_es_owned_process import file_binding,bounded_json


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);plan=load_contract();tests=[]
    base=ROOT/'logs/c010_ce_production_owner_20261025/attempt2'
    for name in ('normal','world_regression','control_unoptimized'):
        c,d=audit_completion(base/name,plan,'synthetic_fixture')
        assert c['actual_model_calls']==c['actual_optimizer_updates']==0 and d['status']=='SYNTHETIC_TEST_ONLY'
        tests.append(dict(name='strict_consumer_'+name,passed=True,decision=d['decision']))
    try:audit_completion(base/'post_publish_tamper',plan,'synthetic_fixture')
    except ValueError as exc:assert 'content changed' in str(exc)
    else:raise AssertionError('Tampered published decision accepted')
    tests.append(dict(name='strict_consumer_rejects_published_mutation',passed=True))
    # Inject only the local binding observation; never edit a source file.
    original=file_binding;target=ROOT/'utils/c010_ce_production_owner.py'
    def changed_binding(path):
        b=original(path)
        return dict(b,sha256='0'*64) if Path(path).resolve()==target.resolve() else b
    with patch('utils.c010_ce_production_owner.file_binding',side_effect=changed_binding):
        try:audit_completion(base/'normal',plan,'synthetic_fixture')
        except ValueError as exc:assert 'assembly/source changed' in str(exc)
        else:raise AssertionError('Changed producer implementation accepted')
    tests.append(dict(name='strict_consumer_rechecks_pinned_producer_source_no_source_mutation',passed=True))
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    bounded_json(out/'offline_review_v1.json',dict(status='STRICT_PRODUCTION_READBACK_PASS_REAL_EXECUTION_DISABLED',passed=len(tests),tests=tests,
        new_child_processes=0,actual_model_calls=0,actual_optimizer_updates=0,old_suites_rerun=False,
        source_fault_injected_in_binding_observation_only=True,
        code_bindings=[file_binding(ROOT/p) for p in ('utils/c010_ce_production_consumer.py','assets/verify_c010_ce_production_consumer_v1.py')]))
    print(json.dumps(dict(status='STRICT_PRODUCTION_READBACK_PASS_REAL_EXECUTION_DISABLED',passed=len(tests),new_child_processes=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
