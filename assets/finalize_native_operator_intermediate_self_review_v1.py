"""Honest intermediate operator archive metadata; no command execution claims."""
from pathlib import Path
import json,hashlib,os,sys
root=Path(__file__).absolute().parents[1];out=root/sys.argv[1];record=sys.argv[2]
def bind(p):
    r=p.read_bytes();return dict(path=p.relative_to(root).as_posix(),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())
def save(name,v):
    with (out/name).open('xb') as f:f.write((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
    return bind(out/name)
actual=json.loads((out/'actual_outcome_v1.json').read_bytes());assert actual['status']=='FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE'
assert actual['sequence']['attempts']['run_outer']==0 and actual['sequence']['first_operation_failure']['stage']=='verify_cpu_archive'
ab=bind(out/'actual_outcome_v1.json');pb=bind(out/'protocol_v1.json')
save('actual_independent_review_v1.json',dict(status=actual['status'],author_is_reviewer=True,independent_review=False,blocking_findings=[],actual_binding=ab,protocol_binding=pb,review_kind='SELF_REVIEW_PRE_RESOURCE_FAILURE'))
docs=[bind(root/p) for p in (record,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')]
wb=save('workbench_check_v1.json',dict(status='BOUND_INTERMEDIATE_OPERATOR_RECORD_ONLY',documentation_bindings=docs,commands_executed=[],CLI_execution_claimed=False))
save('outcome_documentation_review_v1.json',dict(status='PASS_DOCUMENTED_NATIVE_INIT_OPERATOR_BOUNDARY',author_is_reviewer=True,independent_review=False,blocking_findings=[],actual_binding=ab,protocol_binding=pb,documentation_bindings=docs,workbench_binding=wb))
print(json.dumps(dict(status=actual['status'],independent_review=False)))
