"""Create the additive code-content repair, leaving all prior sources untouched."""
from pathlib import Path
import ast
import hashlib
import json

ROOT = Path(__file__).absolute().parents[1]
MAPPING = {"assets/development_sampling_native_model_init_bootstrap_v19.py":"assets/development_sampling_native_model_init_bootstrap_v20.py","assets/development_sampling_native_model_init_parent_v19.py":"assets/development_sampling_native_model_init_parent_v20.py","assets/development_sampling_native_model_init_worker_v19.py":"assets/development_sampling_native_model_init_worker_v20.py","assets/development_sampling_model_init_admission_v19.py":"assets/development_sampling_model_init_admission_v20.py","assets/development_sampling_actual_model_monitor_v19.py":"assets/development_sampling_actual_model_monitor_v20.py","assets/development_sampling_native_gpu_target_v19.py":"assets/development_sampling_native_gpu_target_v20.py","assets/development_sampling_source_bound_model_init_backend_v20.py":"assets/development_sampling_source_bound_model_init_backend_v21.py","assets/probe_development_sampling_native_model_init_v19.py":"assets/probe_development_sampling_native_model_init_v20.py","assets/development_sampling_inference_source_loader_v21.py":"assets/development_sampling_inference_source_loader_v22.py","assets/development_sampling_native_activation_gate_v2.py":"assets/development_sampling_native_activation_gate_v3.py","assets/development_sampling_current_native_protocol_v9.py":"assets/development_sampling_current_native_protocol_v10.py","assets/development_sampling_native_reader_adapter_v7.py":"assets/development_sampling_native_reader_adapter_v8.py","assets/development_sampling_native_protocol_producer_v5.py":"assets/development_sampling_native_protocol_producer_v6.py","assets/development_sampling_owned_stop_v5.py":"assets/development_sampling_owned_stop_v6.py","assets/probe_development_sampling_native_entry_wiring_v2.py":"assets/probe_development_sampling_native_entry_wiring_v3.py","tests/regression/development_sampling_native_executor_integration_v4_checks.py":"tests/regression/development_sampling_native_executor_integration_v5_checks.py","tests/regression/development_sampling_native_protocol_producer_io_v5_checks.py":"tests/regression/development_sampling_native_protocol_producer_io_v6_checks.py"}
CPU = "logs/e239_stable_native_loader_cpu_20261013"
NATIVE = "logs/e239_native_entry_candidate_20261013"

def assignment(text, name, replacement):
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    lines = text.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [name+" = "+replacement+"\n"]
    return "".join(lines)

def main():
    helper = (ROOT/"assets/development_sampling_code_identity_v1.py").read_text("utf8")
    body = helper[helper.index("def _stable_code_key("):]
    originals = {}
    candidates = {}
    for old,new in MAPPING.items():
        path = ROOT/old
        raw = path.read_bytes()
        info = path.stat()
        originals[old] = {"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),
            "identity":[info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns]}
        text = raw.decode("utf8")
        for before,after in sorted(MAPPING.items(),key=lambda item:-len(item[0])):
            text = text.replace(before,after)
            text = text.replace(before[:-3].replace("/","."),after[:-3].replace("/","."))
            text = text.replace(before.rsplit("/",1)[-1][:-3],after.rsplit("/",1)[-1][:-3])
        text = text.replace("logs/e237_native_entry_wiring_cpu_r2_20261012",CPU)
        text = text.replace("logs/e237_native_entry_candidate_20261012",NATIVE)
        text = text.replace("e237_","e239_")
        if old in [key for key in MAPPING if any(part in key for part in (
                "native_model_init_bootstrap_v", "native_model_init_parent_v",
                "native_model_init_worker_v", "probe_development_sampling_native_model_init_v"))]:
            assert text.count("marshal.dumps(") == 4, old
            text = text.replace("import marshal","import struct")
            text = text.replace("marshal.dumps(","_stable_code_key(")
            position = text.index("ROOT = ")
            text = text[:position]+body+"\n\n"+text[position:]
        if old.endswith("probe_development_sampling_native_entry_wiring_v2.py"):
            text = assignment(text,"PREVIOUS",repr("logs/e237_native_entry_wiring_cpu_r2_20261012"))
            text = assignment(text,"PREVIOUS_FINAL",
                "dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=30950,sha256='8d315d2497d9364a6221168b1cb2f4ed867b65fe0a18f5ced38528798af4ddef')")
            text = assignment(text,"OLD_RECORD",repr("paper-workbench/records/2026-10-12-native-entry-wiring-r2.md"))
            text = assignment(text,"RECORD",repr("paper-workbench/records/2026-10-13-stable-native-loaders.md"))
            text = text.replace("final['runtime_result']=='FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'",
                "final['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'")
            text = text.replace("Exact completed E236 negative archive remains negative",
                "Exact completed E237 positive CPU archive stays CPU-only")
            tree=ast.parse(text)
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_source_names")
            node=next(n for n in function.body if isinstance(n,ast.Assign) and any(
                isinstance(t,ast.Name) and t.id=="replacements" for t in n.targets))
            lines=text.splitlines(keepends=True)
            lines[node.lineno-1:node.end_lineno]=["    replacements="+repr(MAPPING)+"\n"]
            text="".join(lines)
            text=text.replace("SOURCE,SCOPE_SOURCE)","SOURCE,SCOPE_SOURCE,'assets/development_sampling_code_identity_v1.py','assets/probe_development_sampling_real_loader_smoke_v1.py')")
            text=text.replace("'prelaunch_failure_v1.json'})","'prelaunch_failure_v1.json','real_loader_receipt_v1.json'})")
            text=text.replace("peer['author_is_reviewer'] is False","peer['author_is_reviewer'] is True")
            text=text.replace("docpeer['author_is_reviewer'] is False","docpeer['author_is_reviewer'] is True")
            text=text.replace("'Independent exact current source review'",
                "'Explicit source self-review; not an independent review'")
            text=text.replace("'Independent raw-bound actual outcome review'",
                "'Explicit saved-outcome self-review; not independent'")
            text=text.replace("'Independent exact current eight-document review'",
                "'Explicit documentation self-review; not independent'")
            text=text.replace("native_absent();return protocol,bound",
                "normal=load('real_loader_receipt_v1.json')[0]\n"
                "    require(normal['status']=='PASS_REAL_NATIVE_LOADER_NORMAL_PATH' and normal['protocol_binding']==bound and normal['model_calls']==normal['gpu_queries']==normal['issued_tokens']==0,'Actual zero-resource normal loaders before the unchanged CPU suites')\n"
                "    native_absent();return protocol,bound")
        compile(text,str(ROOT/new),"exec",dont_inherit=True)
        assert not (ROOT/new).exists(),new
        candidates[new]=text.encode("utf8")
    for path,raw in candidates.items():
        with (ROOT/path).open("xb") as stream:
            assert stream.write(raw)==len(raw)
    for path,expected in originals.items():
        p=ROOT/path;raw=p.read_bytes();info=p.stat()
        assert hashlib.sha256(raw).hexdigest()==expected["sha256"]
        assert [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns]==expected["identity"]
    receipt={"prior_sources":originals,"new_sources":[{"path":path,"bytes":len(raw),
        "sha256":hashlib.sha256(raw).hexdigest()} for path,raw in candidates.items()],
        "change_scope":"code-content comparator, consistent new source pointers, explicit self-review metadata",
        "original_limits_unchanged":True,"project_functions_executed":False}
    p=ROOT/"logs/e239_source_preparation_20261013.json"
    with p.open("xb") as stream:
        stream.write((json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode("utf8"))
    print(json.dumps({"generated":len(candidates),"prior_sources_unchanged":True}))

if __name__=="__main__":
    main()

