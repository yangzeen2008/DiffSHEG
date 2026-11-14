"""Create the follow-up operator without mutating the saved failed attempt."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def assign(text,name,value):
 node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
 lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+" = "+value+"\n"];return "".join(lines)
def main():
 text=(ROOT/"assets/probe_development_sampling_native_init_operator_v2.py").read_text("utf8")
 for a,b in {
  "probe_development_sampling_native_init_operator_v2":"probe_development_sampling_native_init_operator_v3",
  "development_sampling_native_init_operator_v2_checks":"development_sampling_native_init_operator_v3_checks",
  "development_sampling_native_activation_gate_v3":"development_sampling_native_activation_gate_v4",
  "probe_development_sampling_native_model_init_v20":"probe_development_sampling_native_model_init_v21",
  "logs/e239_stable_native_loader_cpu_20261013":"logs/e241_parent_cli_cpu_20261013",
  "logs/e239_native_entry_candidate_20261013":"logs/e241_native_entry_candidate_20261013",
  "logs/e240_real_native_init_operator_20261013":"logs/e242_parent_cli_native_init_20261013",
  "e240_real_native_init_operator_v2":"e242_parent_cli_native_init_v3",
  "paper-workbench/records/2026-10-13-stable-native-loaders.md":"paper-workbench/records/2026-10-13-parent-cli-handshake.md",
  "paper-workbench/records/2026-10-13-native-model-initialization.md":"paper-workbench/records/2026-10-13-native-model-initialization-r2.md"}.items():
  text=text.replace(a,b)
 text=assign(text,"CPU_FINAL","dict(path=CPU_NAMESPACE+'/final_receipt_v1.json',bytes=0,sha256='PENDING_CURRENT_CPU_FINAL')")
 marker="    staged_binding = next(item for item in bindings"
 insert="""    previous_operator_final = dict(path='logs/e240_real_native_init_operator_20261013/final_receipt_v1.json',bytes=33498,sha256='484694e5ebf760dd8a1ad43786174b234b31649dfa428a212005e0e7972f2b0e')
    previous_operator = strict_json(read_bound(previous_operator_final))
    require(previous_operator['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR','Previous native failure is not upgraded')
    for held_row in previous_operator['source_snapshots']+previous_operator['native_raw_capture']['raw_membership']:
        add(held_row)
    previous_record = next(item for item in previous_operator['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-native-model-initialization.md')
    for item in previous_operator['artifact_bindings']+[previous_operator_final,previous_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'Previous native-failure raw preserved')
        add(held_row)
"""
 assert text.count(marker)==1;text=text.replace(marker,insert+marker,1)
 path=ROOT/"assets/probe_development_sampling_native_init_operator_v3.py"
 assert not path.exists();compile(text,str(path),"exec",dont_inherit=True)
 with path.open("xb") as f:f.write(text.encode("utf8"))
 text=(ROOT/"tests/regression/development_sampling_native_init_operator_v2_checks.py").read_text("utf8")
 text=text.replace("probe_development_sampling_native_init_operator_v2","probe_development_sampling_native_init_operator_v3")
 text=text.replace("logs/e239_stable_native_loader_cpu_20261013","logs/e241_parent_cli_cpu_20261013")
 text=text.replace("logs/e239_native_entry_candidate_20261013","logs/e241_native_entry_candidate_20261013")
 path=ROOT/"tests/regression/development_sampling_native_init_operator_v3_checks.py"
 assert not path.exists();compile(text,str(path),"exec",dont_inherit=True)
 with path.open("xb") as f:f.write(text.encode("utf8"))
 print("new operator and two real-loader checks created")
if __name__=="__main__":main()

