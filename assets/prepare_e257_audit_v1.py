"""Adapt the existing second-formula audit; preserve all sampling code."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def main():
    text=(ROOT/'assets/audit_e256_own_history_branch_v1.py').read_text('utf8')
    text=text.replace('assets/probe_e256_own_history_branch_v1.py','assets/probe_e257_second_seed_v1.py').replace('assets/audit_e256_own_history_branch_v1.py','assets/audit_e257_second_seed_v1.py').replace("row['seed']==144123+wi","row['seed']==244123+wi")
    start=text.index("    extension=r.load('scoring_extension_v2.json')");end=text.index("    baseline=r.load('preservation_v1.json')",start)
    text=text[:start]+'''    clarification=r.load('timing_scope_clarification_v1.json');r.verify(clarification['source_snapshot']);assert not clarification['tick_arithmetic_changed']
    assert [x['variant'] for x in a['results']]==['candidate','reference']
    for result in a['results']:
        st,en=result['parent_case_start_sample'],result['parent_case_end_sample'];freq=a['owner_descriptor']['frequency_hz']
        assert st['tick']<result['chain_start_sample']['tick']<result['chain_end_sample']['tick']<en['tick']<a['owner_descriptor']['owner_deadline_tick']
        assert result['parent_case_ticks']==en['tick']-st['tick'] and result['parent_case_seconds']==result['parent_case_ticks']/freq
        assert all(st[k]==en[k]==a['owner_descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
        assert result['parent_case_start_sample']==r.load(f"request_{result['variant']}.json")['case_start_sample']
    assert a['results'][0]['parent_case_end_sample']['tick']<a['results'][1]['parent_case_start_sample']['tick']
    old=ast.parse((ROOT/'assets/probe_e256_own_history_branch_v1.py').read_bytes());new=ast.parse((ROOT/'assets/probe_e257_second_seed_v1.py').read_bytes());worker=lambda t:next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    assert ast.dump(worker(old),include_attributes=False)==ast.dump(worker(new),include_attributes=False)
''' +text[end:]
    text=text.replace("original16_window_replay=True,", "parent_case_endpoints_verified=True,generation_worker_AST_unchanged=True,timing_scope_clarification_binding=r.snapshot(r.NS+'/timing_scope_clarification_v1.json')['binding'],original16_window_replay=True,")
    target=ROOT/'assets/audit_e257_second_seed_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created reversed-seed raw-endpoint and existing quality algebra audit')
if __name__=='__main__':main()
