"""Migrate the retained fixture and preserve the failed CPU generation."""
from pathlib import Path
import ast,json,re,hashlib
ROOT=Path(__file__).absolute().parents[1]
def assign(text,name,value):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+' = '+value+'\n'];return ''.join(lines)
def main():
    first=json.loads((ROOT/'logs/e243_source_preparation_20261013.json').read_bytes())['mapping']
    mapping={current:re.sub(r'_v(\d+)(?=(?:_checks)?\.py$)',lambda m:'_v'+str(int(m[1])+1),current) for current in first.values()}
    composed={old:mapping[current] for old,current in first.items()}
    candidates={};before={}
    for old,new in mapping.items():
        raw=(ROOT/old).read_bytes();st=(ROOT/old).stat();before[old]=(hashlib.sha256(raw).hexdigest(),st.st_mtime_ns,st.st_ctime_ns)
        text=raw.decode('utf8')
        for a,b in sorted(mapping.items(),key=lambda p:-len(p[0])):
            text=text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.')).replace(a.rsplit('/',1)[-1][:-3],b.rsplit('/',1)[-1][:-3])
        text=text.replace('logs/e243_bounded_hash_cpu_20261013','logs/e244_bounded_hash_cpu_20261013').replace('logs/e243_native_entry_candidate_20261013','logs/e244_native_entry_candidate_20261013').replace('e243_','e244_')
        if old.endswith('native_executor_integration_v7_checks.py'):
            needle='        mapping = dict(development_sampling_qpc_contract_v1=types.SimpleNamespace(), development_sampling_native_custody_v4=native)'
            assert text.count(needle)==1
            text=text.replace(needle,needle[:-1]+", development_sampling_native_reference_support_v4=types.SimpleNamespace(\n            wait_original_process_signal=lambda original,deadline:dict(synthetic_only=True,deadline_renewed=False)))")
        if old.endswith('probe_development_sampling_native_entry_wiring_v5.py'):
            text=assign(text,'RECORD',repr('paper-workbench/records/2026-10-13-bounded-hash-budget-r2.md'))
            fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='_source_names')
            node=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='replacements' for t in n.targets))
            lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['    replacements='+repr(mapping)+'\n'];text=''.join(lines)
            text=assign(text,'PREVIOUS',repr('logs/e243_bounded_hash_cpu_20261013'))
            text=assign(text,'PREVIOUS_FINAL',"dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=30955,sha256='cf47c1ba73285a18c5d891bc8f25f383f56b547c866f5482fe7c81867224700c')")
            text=assign(text,'OLD_RECORD',repr('paper-workbench/records/2026-10-13-bounded-hash-budget.md'))
            text=text.replace("and final['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'","and final['runtime_result']=='FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'")
        compile(text,str(ROOT/new),'exec',dont_inherit=True);assert not (ROOT/new).exists();candidates[new]=text.encode('utf8')
    for path,raw in candidates.items():
        with (ROOT/path).open('xb') as f:f.write(raw)
    for path,held in before.items():
        raw=(ROOT/path).read_bytes();st=(ROOT/path).stat();assert (hashlib.sha256(raw).hexdigest(),st.st_mtime_ns,st.st_ctime_ns)==held
    # Operator cloning starts from the current E241 positive operator, so use composed pointers.
    with (ROOT/'logs/e244_source_preparation_20261013.json').open('xb') as f:f.write((json.dumps(dict(mapping=composed,old_sources_unchanged=True,retained_case_count_unchanged=True),sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(generated=len(candidates),retained_cases_added=0)))
if __name__=='__main__':main()
