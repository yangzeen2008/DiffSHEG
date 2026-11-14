"""Add only the parent CLI handshake repair to the preserved real-loader generation."""
from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).absolute().parents[1]
MAPPING={"assets/development_sampling_native_model_init_bootstrap_v20.py":"assets/development_sampling_native_model_init_bootstrap_v21.py","assets/development_sampling_native_model_init_parent_v20.py":"assets/development_sampling_native_model_init_parent_v21.py","assets/development_sampling_native_model_init_worker_v20.py":"assets/development_sampling_native_model_init_worker_v21.py","assets/development_sampling_model_init_admission_v20.py":"assets/development_sampling_model_init_admission_v21.py","assets/development_sampling_actual_model_monitor_v20.py":"assets/development_sampling_actual_model_monitor_v21.py","assets/development_sampling_native_gpu_target_v20.py":"assets/development_sampling_native_gpu_target_v21.py","assets/development_sampling_source_bound_model_init_backend_v21.py":"assets/development_sampling_source_bound_model_init_backend_v22.py","assets/probe_development_sampling_native_model_init_v20.py":"assets/probe_development_sampling_native_model_init_v21.py","assets/development_sampling_inference_source_loader_v22.py":"assets/development_sampling_inference_source_loader_v23.py","assets/development_sampling_native_activation_gate_v3.py":"assets/development_sampling_native_activation_gate_v4.py","assets/development_sampling_current_native_protocol_v10.py":"assets/development_sampling_current_native_protocol_v11.py","assets/development_sampling_native_reader_adapter_v8.py":"assets/development_sampling_native_reader_adapter_v9.py","assets/development_sampling_native_protocol_producer_v6.py":"assets/development_sampling_native_protocol_producer_v7.py","assets/development_sampling_owned_stop_v6.py":"assets/development_sampling_owned_stop_v7.py","assets/probe_development_sampling_native_entry_wiring_v3.py":"assets/probe_development_sampling_native_entry_wiring_v4.py","tests/regression/development_sampling_native_executor_integration_v5_checks.py":"tests/regression/development_sampling_native_executor_integration_v6_checks.py","tests/regression/development_sampling_native_protocol_producer_io_v6_checks.py":"tests/regression/development_sampling_native_protocol_producer_io_v7_checks.py","assets/probe_development_sampling_real_loader_smoke_v1.py":"assets/probe_development_sampling_real_loader_smoke_v2.py"}
def assign(text,name,value):
 node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
 lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+" = "+value+"\n"];return "".join(lines)
def main():
 candidates={};before={}
 for old,new in MAPPING.items():
  raw=(ROOT/old).read_bytes();s=(ROOT/old).stat();before[old]=(hashlib.sha256(raw).hexdigest(),s.st_mtime_ns,s.st_ctime_ns)
  text=raw.decode("utf8")
  for a,b in sorted(MAPPING.items(),key=lambda p:-len(p[0])):
   text=text.replace(a,b).replace(a[:-3].replace("/","."),b[:-3].replace("/",".")).replace(a.rsplit("/",1)[-1][:-3],b.rsplit("/",1)[-1][:-3])
  text=text.replace("logs/e239_stable_native_loader_cpu_20261013","logs/e241_parent_cli_cpu_20261013")
  text=text.replace("logs/e239_native_entry_candidate_20261013","logs/e241_native_entry_candidate_20261013")
  text=text.replace("e239_","e241_")
  if old.endswith("development_sampling_native_model_init_parent_v20.py"):
   needle="    if args==['--native-model-init-parent']:raise SystemExit(run())"
   assert text.count(needle)==1
   text=text.replace(needle,"    if args==['--native-model-init-parent']:\n        gate = _load_canonical_activation_gate()\n        activation_token = gate.load_role_token('parent',root=ROOT)\n        raise SystemExit(run(activation_token))")
  if old.endswith("probe_development_sampling_native_entry_wiring_v3.py"):
   text=assign(text,"PREVIOUS",repr("logs/e239_stable_native_loader_cpu_20261013"))
   text=assign(text,"PREVIOUS_FINAL","dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=31658,sha256='4f9c4298c7bed2483431210a72a11c321a72dc5dfcf112183def9fc3df7d351c')")
   text=assign(text,"OLD_RECORD",repr("paper-workbench/records/2026-10-13-stable-native-loaders.md"))
   text=assign(text,"RECORD",repr("paper-workbench/records/2026-10-13-parent-cli-handshake.md"))
   fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=="_source_names")
   node=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="replacements" for t in n.targets))
   lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=["    replacements="+repr(MAPPING)+"\n"];text="".join(lines)
  compile(text,str(ROOT/new),"exec",dont_inherit=True)
  assert not (ROOT/new).exists()
  candidates[new]=text.encode("utf8")
 for p,r in candidates.items():
  with (ROOT/p).open("xb") as f:f.write(r)
 for p,b in before.items():
  r=(ROOT/p).read_bytes();s=(ROOT/p).stat();assert (hashlib.sha256(r).hexdigest(),s.st_mtime_ns,s.st_ctime_ns)==b
 receipt=dict(new_sources=[dict(path=p,bytes=len(r),sha256=hashlib.sha256(r).hexdigest()) for p,r in candidates.items()],
  change_scope="parent actual CLI loads canonical Gate and real parent token; all other changes are consistent pointers",
  old_sources_unchanged=True,project_functions_executed=False)
 with (ROOT/"logs/e241_source_preparation_20261013.json").open("xb") as f:f.write((json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode("utf8"))
 print(json.dumps({"generated":len(candidates),"old_sources_unchanged":True}))
if __name__=="__main__":main()

