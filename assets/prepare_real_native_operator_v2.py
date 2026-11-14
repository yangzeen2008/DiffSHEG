"""Create the real-loader operator follow-up after the CPU source generation."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]

def set_constant(text,name,value):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id==name for t in n.targets))
    lines=text.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno]=[name+" = "+value+"\n"]
    return "".join(lines)

def main():
    path=ROOT/"assets/probe_development_sampling_native_init_operator_v2.py"
    assert not path.exists()
    text=(ROOT/"assets/probe_development_sampling_native_init_operator_v1.py").read_text("utf8")
    mapping={
        "probe_development_sampling_native_init_operator_v1":"probe_development_sampling_native_init_operator_v2",
        "development_sampling_native_init_operator_v1_checks":"development_sampling_native_init_operator_v2_checks",
        "development_sampling_native_activation_gate_v2":"development_sampling_native_activation_gate_v3",
        "probe_development_sampling_native_model_init_v19":"probe_development_sampling_native_model_init_v20"}
    for old,new in mapping.items():text=text.replace(old,new)
    text=text.replace("import marshal","import struct")
    text=text.replace("marshal.dumps(","_stable_code_key(")
    helper=(ROOT/"assets/development_sampling_code_identity_v1.py").read_text("utf8")
    helper=helper[helper.index("def _stable_code_key("):]
    position=text.index("ROOT = ")
    text=text[:position]+helper+"\n\n"+text[position:]
    text=set_constant(text,"NAMESPACE",repr("logs/e240_real_native_init_operator_20261013"))
    text=set_constant(text,"CPU_NAMESPACE",repr("logs/e239_stable_native_loader_cpu_20261013"))
    text=set_constant(text,"NATIVE_NAMESPACE",repr("logs/e239_native_entry_candidate_20261013"))
    text=set_constant(text,"SCHEMA",repr("e240_real_native_init_operator_v2"))
    text=set_constant(text,"TEST_CLASS",repr("ActualNativeLoaderChecks"))
    text=set_constant(text,"OLD_RECORD",repr("paper-workbench/records/2026-10-13-stable-native-loaders.md"))
    text=set_constant(text,"RECORD",repr("paper-workbench/records/2026-10-13-native-model-initialization.md"))
    text=set_constant(text,"CPU_FINAL","dict(path=CPU_NAMESPACE+'/final_receipt_v1.json',bytes=0,sha256='PENDING_CURRENT_CPU_FINAL')")
    text=text.replace("== 8","== 2").replace("controls=8","controls=2").replace("fresh_controls=8","fresh_controls=2")
    text=text.replace("('tests',8)","('tests',2)").replace("('fresh_tests',8)","('fresh_tests',2)")
    text=text.replace("result.testsRun == 8","result.testsRun == 2").replace("len(headers) == 8","len(headers) == 2")
    text=text.replace("len(bindings) == 22","len(bindings) == 23").replace("== 22","== 23")
    text=text.replace("== 80","== 82").replace("core_sources=80","core_sources=82").replace("original_core_source_count=80","original_core_source_count=82")
    text=text.replace("peer['author_is_reviewer'] is False","peer['author_is_reviewer'] is True")
    text=text.replace("docpeer['author_is_reviewer'] is False","docpeer['author_is_reviewer'] is True")
    text=text.replace("'Independent raw-bound new two-source review'","'Explicit labelled source self-review; not independent'")
    text=text.replace("'Independent raw-bound actual outcome review'","'Explicit labelled actual self-review; not independent'")
    text=text.replace("'Independent exact current eight-document and workbench review'","'Explicit labelled documentation self-review; not independent'")
    text=text.replace("Exactly eight new operator controls","Exactly two actual loader controls")
    text=text.replace("All eight reviewed CPU controls","Both actual loader CPU controls")
    # The prior failed operator is additional immutable evidence, not a source of authority.
    marker="    staged_binding = next(item for item in bindings"
    insert="""    old_operator_final = dict(path='logs/e238_native_init_operator_20261012/final_receipt_v1.json',bytes=30254,sha256='d0c315c0bdf2159f669633d2485cf891b87a987529314445708d51a783c5e802')
    saved = strict_json(read_bound(old_operator_final))
    require(saved['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE','Old operator failure remains failed')
    for source_row in saved['source_snapshots']:
        add(source_row)
    old_record = next(item for item in saved['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-12-native-init-operator.md')
    for item in saved['artifact_bindings']+[old_operator_final,old_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'Old failed operator raw is unchanged')
        add(held_row)
"""
    assert text.count(marker)==1
    text=text.replace(marker,insert+marker,1)
    text=text.replace("CPU80_closed23_immutable_R080","CPU82_closed24_immutable_R082_plus_E238")
    text=text.replace("original_CPU80_native76","current_CPU82_native76")
    compile(text,str(path),"exec",dont_inherit=True)
    with path.open("xb") as stream:stream.write(text.encode("utf8"))
    print("created real-loader operator v2; CPU_FINAL still pending")

if __name__=="__main__":main()

