"""New operator only; frozen E244 core sources and Native namespace unchanged."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).absolute().parents[1]
def main():
    mapping={'assets/probe_development_sampling_native_init_operator_v4.py':'assets/probe_development_sampling_native_init_operator_v5.py','tests/regression/development_sampling_native_init_operator_v4_checks.py':'tests/regression/development_sampling_native_init_operator_v5_checks.py'}
    candidates={}
    for old,new in mapping.items():
        text=(ROOT/old).read_text('utf8')
        for a,b in mapping.items():text=text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.')).replace(a.rsplit('/',1)[-1][:-3],b.rsplit('/',1)[-1][:-3])
        text=text.replace('logs/e245_bounded_hash_native_init_20261013','logs/e246_bounded_hash_native_init_20261013').replace('e245_bounded_hash_native_init_v4','e246_bounded_hash_native_init_v5').replace('paper-workbench/records/2026-10-13-bounded-hash-native-init.md','paper-workbench/records/2026-10-13-bounded-hash-native-init-r2.md').replace('Explicit E245 operator','Explicit E246 operator')
        if old.startswith('assets/'):
            marker='    staged_binding = next(item for item in bindings'
            insert='''    path_failure_binding=dict(path='logs/e245_bounded_hash_native_init_20261013/final_receipt_v1.json',bytes=30889,sha256='5534a86ac70245f7a138f6fef84cab39ade59f170792ee15a5c5d96bee7389ea')
    path_failure=strict_json(read_bound(path_failure_binding))
    require(path_failure['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE','Original path failure remains pre-resource')
    for held_row in path_failure['source_snapshots']:
        add(held_row)
    path_record=next(item for item in path_failure['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-bounded-hash-native-init.md')
    for item in path_failure['artifact_bindings']+[path_failure_binding,path_record]:
        unused,held_row=raw_snapshot(item['path']);require(held_row['binding']==item,'Original path failure raw preserved');add(held_row)
'''
            assert text.count(marker)==1;text=text.replace(marker,insert+marker)
        compile(text,str(ROOT/new),'exec',dont_inherit=True);assert not (ROOT/new).exists();candidates[new]=text.encode('utf8')
    for path,raw in candidates.items():
        with (ROOT/path).open('xb') as f:f.write(raw)
    print(json.dumps(dict(generated=2,current_core_sources_changed=False)))
if __name__=='__main__':main()
