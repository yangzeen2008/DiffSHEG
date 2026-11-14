"""Fresh operator for lossless parent publication; preserve the actual E246 failure."""
from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).absolute().parents[1]
def assign(text,name,value):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+' = '+value+'\n'];return ''.join(lines)
def main():
    mapping=json.loads((ROOT/'logs/e247_source_preparation_20261013.json').read_bytes())['mapping']
    mapping.update({'assets/probe_development_sampling_native_init_operator_v5.py':'assets/probe_development_sampling_native_init_operator_v6.py','tests/regression/development_sampling_native_init_operator_v5_checks.py':'tests/regression/development_sampling_native_init_operator_v6_checks.py'})
    candidates={}
    for old in ('assets/probe_development_sampling_native_init_operator_v5.py','tests/regression/development_sampling_native_init_operator_v5_checks.py'):
        text=(ROOT/old).read_text('utf8')
        for a,b in sorted(mapping.items(),key=lambda p:-len(p[0])):text=text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.')).replace(a.rsplit('/',1)[-1][:-3],b.rsplit('/',1)[-1][:-3])
        for a,b in {
            'logs/e244_bounded_hash_cpu_20261013':'logs/e247_parent_receipt_cpu_20261013',
            'logs/e244_native_entry_candidate_20261013':'logs/e247_native_entry_candidate_20261013',
            'logs/e246_bounded_hash_native_init_20261013':'logs/e248_parent_receipt_native_init_20261013',
            'e246_bounded_hash_native_init_v5':'e248_parent_receipt_native_init_v6',
            'paper-workbench/records/2026-10-13-bounded-hash-budget-r2.md':'paper-workbench/records/2026-10-13-parent-receipt-codec.md',
            'paper-workbench/records/2026-10-13-bounded-hash-native-init-r2.md':'paper-workbench/records/2026-10-13-parent-receipt-native-init.md',
            'Explicit E246 operator for the bound E244 zero-forward entry.':'Explicit E248 operator for the bound E247 zero-forward entry.'}.items():text=text.replace(a,b)
        if old.startswith('assets/'):
            p=ROOT/'logs/e247_parent_receipt_cpu_20261013/final_receipt_v1.json';raw=p.read_bytes()
            final=json.loads(raw);assert final['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'
            text=assign(text,'CPU_FINAL',repr(dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
            marker='    staged_binding = next(item for item in bindings'
            insert='''    publication_failure_binding=dict(path='logs/e246_bounded_hash_native_init_20261013/final_receipt_v1.json',bytes=35316,sha256='94773c9659b7be1b2a78515d627a33bfd337ce1a89d492ca135b9389d075c324')
    publication_failure=strict_json(read_bound(publication_failure_binding))
    require(publication_failure['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR','E246 publication failure remains failed')
    for row in publication_failure['source_snapshots']+publication_failure['native_raw_capture']['raw_membership']:
        add(row)
    publication_record=next(item for item in publication_failure['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-bounded-hash-native-init-r2.md')
    for item in publication_failure['artifact_bindings']+[publication_failure_binding,publication_record]:
        unused,row=raw_snapshot(item['path']);require(row['binding']==item,'E246 actual worker success and parent publication failure preserved');add(row)
'''
            assert text.count(marker)==1;text=text.replace(marker,insert+marker)
        p=ROOT/mapping[old];assert not p.exists();compile(text,str(p),'exec',dont_inherit=True);candidates[p]=text.encode('utf8')
    for path,raw in candidates.items():
        with path.open('xb') as f:f.write(raw)
    print(json.dumps(dict(generated=2,old_failure_preserved=True)))
if __name__=='__main__':main()
