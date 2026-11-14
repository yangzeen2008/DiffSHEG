"""Create a fresh operator preserving the E242 timeout and closure failure."""
from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).absolute().parents[1]
def assign(text,name,value):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+' = '+value+'\n'];return ''.join(lines)
def main():
    mapping=json.loads((ROOT/'logs/e244_source_preparation_20261013.json').read_bytes())['mapping']
    mapping.update({'assets/probe_development_sampling_native_init_operator_v3.py':'assets/probe_development_sampling_native_init_operator_v4.py',
        'tests/regression/development_sampling_native_init_operator_v3_checks.py':'tests/regression/development_sampling_native_init_operator_v4_checks.py'})
    candidates={}
    for old in ('assets/probe_development_sampling_native_init_operator_v3.py','tests/regression/development_sampling_native_init_operator_v3_checks.py'):
        text=(ROOT/old).read_text('utf8')
        for a,b in sorted(mapping.items(),key=lambda p:-len(p[0])):
            text=text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.')).replace(a.rsplit('/',1)[-1][:-3],b.rsplit('/',1)[-1][:-3])
        for a,b in {
            'logs/e241_parent_cli_cpu_20261013':'logs/e244_bounded_hash_cpu_20261013',
            'logs/e241_native_entry_candidate_20261013':'logs/e244_native_entry_candidate_20261013',
            'logs/e242_parent_cli_native_init_20261013':'logs/e245_bounded_hash_native_init_20261013',
            'e242_parent_cli_native_init_v3':'e245_bounded_hash_native_init_v4',
            'paper-workbench/records/2026-10-13-parent-cli-handshake.md':'paper-workbench/records/2026-10-13-bounded-hash-budget-r2.md',
            'paper-workbench/records/2026-10-13-native-model-initialization-r2.md':'paper-workbench/records/2026-10-13-bounded-hash-native-init.md',
            'Explicit E240 operator for the bound E239 zero-forward entry.':'Explicit E245 operator for the bound E244 zero-forward entry.'}.items():text=text.replace(a,b)
        if old.startswith('assets/'):
            p=ROOT/'logs/e244_bounded_hash_cpu_20261013/final_receipt_v1.json';raw=p.read_bytes()
            value=json.loads(raw);assert value['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'
            text=assign(text,'CPU_FINAL',repr(dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
            marker='    staged_binding = next(item for item in bindings'
            insert='''    timeout_final = dict(path='logs/e242_parent_cli_native_init_20261013/final_receipt_v1.json',bytes=34970,sha256='a6f70cf1f0a282ad90ad6ce48ec1635659ebb477c4ebfeeaf481ad24c306ad56')
    timeout = strict_json(read_bound(timeout_final))
    require(timeout['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR', 'E242 timeout remains failed')
    for held_row in timeout['source_snapshots']+timeout['native_raw_capture']['raw_membership']:
        add(held_row)
    timeout_record = next(item for item in timeout['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-native-model-initialization-r2.md')
    for item in timeout['artifact_bindings']+[timeout_final,timeout_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'E242 original timeout and closure evidence preserved')
        add(held_row)
'''
            assert text.count(marker)==1;text=text.replace(marker,insert+marker,1)
        path=ROOT/mapping[old];assert not path.exists();compile(text,str(path),'exec',dont_inherit=True)
        candidates[path]=text.encode('utf8')
    for path,raw in candidates.items():
        with path.open('xb') as f:f.write(raw)
    print(json.dumps(dict(generated=len(candidates),previous_failure_preserved=True)))
if __name__=='__main__':main()
