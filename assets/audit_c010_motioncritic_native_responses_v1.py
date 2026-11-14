"""Read all saved scores and frozen captures; no new critic/model calls."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_motioncritic_native_GPU_response_closure_20261102'
CPU=ROOT/'logs/c010_motioncritic_explicit_CPU_response_20261102'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def binding(p):
    h=hashlib.sha256();size=0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b);size+=len(b)
    return dict(path=str(p),bytes=size,sha256=h.hexdigest())


def main():
    import psutil
    p=read(OUT/'plan_v1.json');r=read(OUT/'result_v1.json');panel=read(OUT/'scored_panel_v1.json')
    assert all(binding(Path(b['path']))==b for b in p['inputs'])
    assert r['rows']==panel['rows'] and r['summary']==panel['summary']
    assert len(r['rows'])==r['model_calls']==28 and r['parameter_updates']==0
    physical=read(CPU/'pre_score_quaternion_readback_v1.json')['measurements']
    assert len(physical)==28
    for actual,saved in zip(r['rows'],physical):
        assert all(actual[k]==v for k,v in saved.items())
    by_example={}
    for i in range(4):
        group=[x for x in r['rows'] if x['example']==i]
        assert len(group)==7 and len({x['control'] for x in group})==7
        base=next(x for x in group if x['control']=='original')
        for row in group:
            difference=Decimal(str(row['critic_score']))-Decimal(str(base['critic_score']))
            assert abs(float(difference)-row['score_minus_original'])<1e-12
        by_example[i]={x['control']:x for x in group}
    checks={}
    for name,saved in r['summary'].items():
        rows=[x for x in r['rows'] if x['control']==name]
        assert saved['higher']==sum(x['score_minus_original']>0 for x in rows)
        assert saved['lower']==sum(x['score_minus_original']<0 for x in rows)
        assert saved['score_changes']==[x['score_minus_original'] for x in rows]
        checks[name]=dict(higher=saved['higher'],lower=saved['lower'])
    ratios=[]
    for i,g in by_example.items():
        base=g['original']
        for name,row in g.items():
            ratios.append(dict(example=i,control=name,amplitude_ratio=row['amplitude_rad']/base['amplitude_rad'],
                jerk_ratio=row['jerk_per_frame3']/base['jerk_per_frame3'],score_delta=row['score_minus_original']))
        assert g['arm_alternating_0p1rad']['jerk_per_frame3']>base['jerk_per_frame3']
        assert g['arm_frame_swap']['jerk_per_frame3']>base['jerk_per_frame3']
        assert abs(g['arm_frame_swap']['amplitude_rad']-base['amplitude_rad'])<1e-6
        assert g['arm_static']['amplitude_rad']<1e-6 and g['full_static']['amplitude_rad']<1e-6
    target_names={'run_c010_motioncritic_native_controls_v1.py','run_c010_motioncritic_native_controls_FP64_v1.py',
                  'score_c010_motioncritic_native_controls_CPU_v2.py','score_c010_motioncritic_native_controls_GPU_v1.py',
                  'score_c010_motioncritic_native_controls_GPU_closure_v1.py'}
    active=[]
    for proc in psutil.process_iter(['pid','cmdline']):
        try:
            if any(Path(str(a)).name in target_names for a in proc.info['cmdline'] or []):active.append(proc.info)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    assert not active
    assert r['peak_GPU_reserved_bytes']<=1<<30
    assert r['total_model_calls_including_current']==61
    output=dict(status='ALL28_SCORE_PHYSICAL_ASSOCIATION_AND_PROCESS_EXIT_READBACK_PASS',
        score_delta_checks=28,summary_group_checks=7,physical_row_association_checks=28,
        paired_ratios=ratios,count_summary=checks,all4_jitter_and_swap_have_higher_jerk=True,
        active_scope_processes=active,remaining_GPU_allocator_before_process_exit_bytes=r['GPU_allocated_bytes_after_cleanup'],
        process_exit_required_and_observed=True,model_calls_this_audit=0,parameter_updates=0,
        total_forward_calls_all_scopes=61,queued_actions=[])
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in output.items() if k!='paired_ratios'},ensure_ascii=False))


if __name__=='__main__':main()
