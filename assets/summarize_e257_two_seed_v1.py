"""CPU two-seed synthesis and scientific plot; no model or training execution."""
from pathlib import Path
import ast,importlib.util,io,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e257_runner',ROOT/'assets/probe_e257_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def main():
    start=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=r.load('protocol_v1.json');r.check_sources(p)
    inputs=[];qualities=[];actuals=[];generated={};timings=[];case_rows=[]
    for ns,seed,order in (('logs/e256_own_history_branch_20261013',144123,['reference','candidate']),(r.NS,244123,['candidate','reference'])):
        actual_path=ns+'/actual_outcome_v1.json';quality_path=ns+'/quality_metrics_v1.json';inputs += [r.snapshot(actual_path),r.snapshot(quality_path)]
        a=json.loads((ROOT/actual_path).read_bytes());q=json.loads((ROOT/quality_path).read_bytes());assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and [x['variant'] for x in a['results']]==order
        for x in a['results']:
            b=x['committed_binding'];assert r.snapshot(b['path'])['binding']==b;inputs.append(r.snapshot(b['path']));generated[(x['variant'],seed)]=np.load(ROOT/b['path'],allow_pickle=False)
        assert np.array_equal(generated[('reference',seed)][...,141:],generated[('candidate',seed)][...,141:])
        reference=next(x for x in a['results'] if x['variant']=='reference');candidate=next(x for x in a['results'] if x['variant']=='candidate')
        row=dict(seed=seed,order=order,reference_sampling_seconds=reference['sampling_seconds'],candidate_sampling_seconds=candidate['sampling_seconds'],sampling_reference_over_candidate=reference['sampling_seconds']/candidate['sampling_seconds'],sampling_cost_reduction_percent=100*(1-candidate['sampling_seconds']/reference['sampling_seconds']))
        if seed==244123:
            row.update(reference_parent_case_seconds=reference['parent_case_seconds'],candidate_parent_case_seconds=candidate['parent_case_seconds'],parent_case_reference_over_candidate=reference['parent_case_seconds']/candidate['parent_case_seconds'],parent_case_cost_reduction_percent=100*(1-candidate['parent_case_seconds']/reference['parent_case_seconds']))
        timings.append(row);case_rows+=q['case_rows'];qualities.append(q);actuals.append(a)
    regions_path=ROOT/'assets/analyze_official_pair_quality_regions.py';spec=importlib.util.spec_from_file_location('e257_regions',regions_path);regions=importlib.util.module_from_spec(spec);spec.loader.exec_module(regions)
    def budget():assert time.monotonic()-start<30 and regions.peak_rss_bytes()<2<<30
    joints=regions.literal_names(ROOT/'datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=regions.literal_names(ROOT/'utils/deployment_contract.py','FACIAL_CHANNELS');pose,face=regions.groups_from_names(joints,facial)
    bank_row=next(x for x in p['materials'] if x['role']=='bank');r.verify(dict(binding=bank_row['binding'],identity=bank_row['identity']))
    with np.load(ROOT/bank_row['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    scopes=dict(complete180=(0,180),cold30=(0,30),continuation150=(30,180))
    # Reuse the exact already frozen physical formulas, no simplified jerk surrogate.
    tree=ast.parse((ROOT/'assets/score_e257_second_seed_v1.py').read_bytes());score=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='score');nodes=[n for n in score.body if isinstance(n,ast.FunctionDef) and n.name in ('samples','summarize')];assert len(nodes)==2
    ns=dict(np=np,Rotation=Rotation,regions=regions,bank=bank,scopes=scopes,generated=generated,pose=pose,face=face,facial=facial,budget=budget)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/'assets/score_e257_second_seed_v1.py'),'exec'),ns)
    aggregates=[]
    for variant in ('reference','candidate'):
        for scope in scopes:
            stats=ns['summarize']([ns['samples'](variant,seed,ci,scope) for seed in (144123,244123) for ci in range(4)])
            # Alternate aggregate RMS arithmetic from the two independently audited runs.
            x=[next(row['statistics'] for row in q['aggregate_rows'] if row['variant']==variant and row['scope']==scope) for q in qualities]
            assert abs(stats['pose']['arm']['pose_rms_deg']-math.sqrt(math.fsum(y['pose']['arm']['pose_rms_deg']**2 for y in x)/2))<1e-9
            assert abs(stats['face']['mouth_jaw']['rmse']-math.sqrt(math.fsum(y['face']['mouth_jaw']['rmse']**2 for y in x)/2))<1e-12
            aggregates.append(dict(variant=variant,scope=scope,statistics=stats))
    old_path='logs/e251_self_history_quality_20261013/quality_metrics_v1.json';inputs.append(r.snapshot(old_path));uniform=json.loads((ROOT/old_path).read_bytes());oldstats=next(x['statistics'] for x in uniform['aggregate_rows'] if x['steps']==50 and x['scope']=='complete180')
    full={x['variant']:x['statistics'] for x in aggregates if x['scope']=='complete180'}
    assert abs(full['reference']['pose']['arm']['pose_rms_deg']-oldstats['pose']['arm']['pose_rms_deg'])<1e-9 and abs(full['reference']['face']['mouth_jaw']['rmse']-oldstats['face']['mouth_jaw']['rmse'])<1e-12
    per_clip=[]
    for clip in p['clips']:
        row=dict(clip=clip)
        for variant in ('reference','candidate'):
            vals=[x['statistics']['pose']['arm']['pose_rms_deg'] for x in case_rows if x['variant']==variant and x['scope']=='complete180' and x['clip']==clip];assert len(vals)==2
            row[variant+'_arm_RMS_deg']=math.sqrt(math.fsum(x*x for x in vals)/2)
        row['arm_change_percent']=100*(row['candidate_arm_RMS_deg']/row['reference_arm_RMS_deg']-1);per_clip.append(row)
    uniform25=next(x['statistics'] for x in uniform['aggregate_rows'] if x['steps']==25 and x['scope']=='complete180')
    # The uniform25 control is quality-only: its older one-hook timing is not mixed in.
    fig,ax=plt.subplots(2,2,figsize=(12,7),dpi=120,constrained_layout=True)
    loc=np.arange(2);width=.32
    ax[0,0].bar(loc-width/2,[x['reference_sampling_seconds'] for x in timings],width,label='Joint RK4/50',color='#2376b7');ax[0,0].bar(loc+width/2,[x['candidate_sampling_seconds'] for x in timings],width,label='E50 / G25',color='#d67c20');ax[0,0].set_xticks(loc);ax[0,0].set_xticklabels(['144123: R then C','244123: C then R']);ax[0,0].set_ylabel('sampling seconds (16 windows)');ax[0,0].set_title('Observed paired cost, cache included');ax[0,0].legend(fontsize=8)
    specs=[('Arm RMS','pose','arm','pose_rms_deg'),('Finger RMS','pose','finger','pose_rms_deg'),('Mouth RMSE','face','mouth_jaw','rmse')];x=np.arange(3)
    pct=lambda stats:[100*(stats[s][g][k]/full['reference'][s][g][k]-1) for _,s,g,k in specs]
    ax[0,1].bar(x-width/2,pct(uniform25),width,label='Joint RK4/25',color='#999999');ax[0,1].bar(x+width/2,pct(full['candidate']),width,label='E50 / G25',color='#d67c20');ax[0,1].axhline(0,color='#333',lw=.7);ax[0,1].set_xticks(x);ax[0,1].set_xticklabels([y[0] for y in specs]);ax[0,1].set_ylabel('change vs joint50 (%)');ax[0,1].set_title('Complete180 pooled quality (two seeds)');ax[0,1].legend(fontsize=8)
    ax[1,0].bar(np.arange(4),[x['arm_change_percent'] for x in per_clip],color='#d67c20');ax[1,0].axhline(0,color='#333',lw=.7);ax[1,0].set_xticks(np.arange(4));ax[1,0].set_xticklabels(['Wayne','Scott','Solomon','Lawrence']);ax[1,0].set_ylabel('arm RMS change (%)');ax[1,0].set_title('All four clip-level results retained')
    cont=[('Arm jerk','arm','jerk_over_gt'),('Finger jerk','finger','jerk_over_gt')];x=np.arange(2)
    for offset,stats,label,color in ((-width/2,full['reference'],'Joint50','#2376b7'),(width/2,full['candidate'],'E50 / G25','#d67c20')):ax[1,1].bar(x+offset,[stats['pose'][group][key] for _,group,key in cont],width,label=label,color=color)
    ax[1,1].set_xticks(x);ax[1,1].set_xticklabels([y[0] for y in cont]);ax[1,1].set_ylabel('local-increment jerk proxy / GT');ax[1,1].set_title('Continuity cost remains visible');ax[1,1].legend(fontsize=8)
    for a in ax.ravel():a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    fig.suptitle('Open development: 4 seen clips x 2 seeds; descriptive, no CI or noninferiority margin',fontsize=12)
    plot=r.OUT/'paired_cost_quality_v1.png';buffer=io.BytesIO();fig.savefig(buffer,format='png');plt.close(fig);figure_raw=buffer.getvalue()
    if plot.exists():assert plot.read_bytes()==figure_raw,'Existing verified scientific figure unchanged'
    else:
        with plot.open('xb') as f:f.write(figure_raw)
    budget()
    for item in inputs:r.verify(item)
    total_ref=sum(x['reference_sampling_seconds'] for x in timings);total_can=sum(x['candidate_sampling_seconds'] for x in timings)
    case_refs=[dict(seed=seed,quality_binding=r.snapshot(ns+'/quality_metrics_v1.json')['binding'],row_indices=list(range(24))) for ns,seed in (('logs/e256_own_history_branch_20261013',144123),(r.NS,244123))]
    assert len(case_rows)==48
    report=dict(status='COMPLETE_TWO_SEED_REVERSED_ORDER_SYNTHESIS',timing_pairs=timings,pooled_timing_descriptive=dict(reference_seconds=total_ref,candidate_seconds=total_can,reference_over_candidate=total_ref/total_can,cost_reduction_percent=100*(1-total_can/total_ref)),case_row_references=case_refs,retained_case_row_count=48,aggregate_rows=aggregates,per_clip_arm_rows=per_clip,uniform25_quality_control_binding=r.snapshot(old_path)['binding'],uniform25_old_timing_not_compared=True,
        input_snapshots=inputs,source_snapshot=r.snapshot('assets/summarize_e257_two_seed_v1.py'),figure_binding=r.snapshot(r.NS+'/paired_cost_quality_v1.png')['binding'],support=dict(clips=4,seeds=2,sequence_slots_per_variant=8,physical_generated_frames_per_variant=1440,unique_GT_frames=720,GT_reused_across_seeds_and_variants=True,windows_and_frames_not_independent=True),
        complete_expression_bitwise_preserved_both_seeds=True,seed_and_order_changed_together=True,no_order_bias_elimination_claim=True,no_confidence_interval=True,formal_margin='NOT_SET',quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',training_admission='NO_GO',author_is_reviewer=True,independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,elapsed_seconds=time.monotonic()-start,observed_peak_rss_bytes=regions.peak_rss_bytes())
    print(json.dumps(dict(status=report['status'],binding=r.save('two_seed_summary_v1.json',report),timing_pairs=timings,complete180=full,per_clip=per_clip)))
if __name__=='__main__':main()
