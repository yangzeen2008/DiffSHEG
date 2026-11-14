"""Record explicitly labelled self-review for an intermediate completed CPU archive."""
from pathlib import Path
import json,hashlib,os,sys
root=Path(__file__).absolute().parents[1]
out=root/sys.argv[1]
record=sys.argv[2]
def bind(p):
 r=p.read_bytes();return dict(path=p.relative_to(root).as_posix(),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())
def save(name,value):
 r=(json.dumps(value,sort_keys=True,separators=(",",":"))+chr(10)).encode("utf8")
 with (out/name).open("xb") as f:f.write(r);f.flush();os.fsync(f.fileno())
 return bind(out/name)
actual=json.loads((out/"actual_outcome_v1.json").read_bytes())
assert actual["status"]=="PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY" and actual["failures"]==[]
for filename,count in (("control_receipt_v1.json",54),("producer_io_receipt_v1.json",12)):
 v=json.loads((out/filename).read_bytes())
 assert v["status"]=="PASS" and v["tests"]==count and all(v[k]==0 for k in ("failures","errors","skipped"))
normal=json.loads((out/"real_loader_receipt_v1.json").read_bytes())
assert normal["normal_modules"]==5 and normal["mock_callbacks"]==0
ab=bind(out/"actual_outcome_v1.json");pb=bind(out/"protocol_v1.json")
save("actual_independent_review_v1.json",dict(status=actual["status"],author_is_reviewer=True,independent_review=False,
 review_kind="SELF_REVIEW_WITH_RAW_NORMAL_LOAD",blocking_findings=[],actual_binding=ab,protocol_binding=pb,
 real_loader_binding=bind(out/"real_loader_receipt_v1.json"),saved_counts_verified=True))
paths=(record,"paper-workbench/tasks.md","paper-workbench/experiments.md","paper-workbench/decisions.md",
 "paper-workbench/records/README.md","paper-workbench/DASHBOARD.md","PROGRESS.md","PAPER_WORKBENCH.md")
docs=[bind(root/p) for p in paths]
wb=save("workbench_check_v1.json",dict(status="BOUND_INTERMEDIATE_CPU_RECORD_ONLY",documentation_bindings=docs,
 commands_executed=[],CLI_execution_claimed=False,actual_binding=ab,protocol_binding=pb,independent_review=False))
save("outcome_documentation_review_v1.json",dict(status="PASS_DOCUMENTED_NATIVE_ENTRY_CPU_BOUNDARY",
 author_is_reviewer=True,independent_review=False,blocking_findings=[],actual_binding=ab,protocol_binding=pb,
 documentation_bindings=docs,workbench_binding=wb))
print(json.dumps({"status":actual["status"],"self_review":True,"independent_review":False}))

