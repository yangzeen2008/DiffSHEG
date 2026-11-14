# -*- coding: utf-8 -*-
"""Reaggregate the frozen physical formulas for both open-val seeds."""
from pathlib import Path
import ast,importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e261_runner',ROOT/'assets/probe_e261_open_val_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def main():
    start=time.monotonic();import numpy as np
    from scipy.spatial.transform import Rotation
    p=r.load('protocol_v1.json');r.check_sources(p);inputs=[];qualities=[];generated={};timings=[];case_refs=[]
    for directory,seed in [('logs/e260_open_val_sampling_20261013',144123),(r.NS,244123)]:
        a=json.loads((ROOT/directory/'actual_outcome_v1.json').read_bytes());q=json.loads((ROOT/directory/'quality_metrics_v1.json').read_bytes());review=json.loads((ROOT/directory/'actual_self_review_v1.json').read_bytes());prior=json.loads((ROOT/directory/'protocol_v1.json').read_bytes())
        assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and q['complete_expression_bitwise_equal'] and prior['seed']==seed and prior['clips']==p['clips'] and prior['materials']==p['materials'] and [x['variant'] for x in a['results']]==['reference','candidate']
        assert review['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT' and not review['blocking_findings']
        inputs += [r.snapshot(directory+'/'+name) for name in ('protocol_v1.json','actual_outcome_v1.json','quality_metrics_v1.json','actual_self_review_v1.json')]
        for x in a['results']:
            b=x['committed_binding'];assert r.snapshot(b['path'])['binding']==b;inputs.append(r.snapshot(b['path']));generated[x['variant'],seed]=np.load(ROOT/b['path'],allow_pickle=False)
        assert np.array_equal(generated['reference',seed][...,141:],generated['candidate',seed][...,141:])
        ref,can=a['results'];timings.append(dict(seed=seed,order=['reference','candidate'],reference_sampling_seconds=ref['sampling_seconds'],candidate_sampling_seconds=can['sampling_seconds'],sampling_cost_reduction_percent=100*(1-can['sampling_seconds']/ref['sampling_seconds']),sampling_reference_over_candidate=ref['sampling_seconds']/can['sampling_seconds'],reference_parent_case_seconds=ref['parent_case_seconds'],candidate_parent_case_seconds=can['parent_case_seconds'],parent_case_cost_reduction_percent=100*(1-can['parent_case_seconds']/ref['parent_case_seconds']),parent_case_reference_over_candidate=ref['parent_case_seconds']/can['parent_case_seconds']))
        qualities.append(q);case_refs.append(dict(seed=seed,quality_binding=r.snapshot(directory+'/quality_metrics_v1.json')['binding'],row_indices=list(range(24))))
    region_spec=importlib.util.spec_from_file_location('e261_regions',ROOT/'assets/analyze_official_pair_quality_regions.py');regions=importlib.util.module_from_spec(region_spec);region_spec.loader.exec_module(regions)
    def budget():assert time.monotonic()-start<30 and regions.peak_rss_bytes()<2<<30
    names=regions.literal_names(ROOT/'datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=regions.literal_names(ROOT/'utils/deployment_contract.py','FACIAL_CHANNELS');pose,face=regions.groups_from_names(names,facial)
    bankrow=next(x for x in p['materials'] if x['role']=='bank');r.verify(dict(binding=bankrow['binding'],identity=bankrow['identity']))
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    scopes=dict(complete180=(0,180),cold30=(0,30),continuation150=(30,180));source='assets/score_e261_open_val_second_seed_v1.py'
    score=next(x for x in ast.parse((ROOT/source).read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name=='score');nodes=[x for x in score.body if isinstance(x,ast.FunctionDef) and x.name in ('samples','summarize')];assert len(nodes)==2
    context=dict(np=np,Rotation=Rotation,regions=regions,bank=bank,generated=generated,scopes=scopes,pose=pose,face=face,facial=facial,budget=budget)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/source),'exec'),context)
    aggregates=[]
    for variant in ('reference','candidate'):
        for scope in scopes:
            stats=context['summarize']([context['samples'](variant,seed,ci,scope) for seed in (144123,244123) for ci in range(4)])
            old=[next(x['statistics'] for x in q['aggregate_rows'] if x['variant']==variant and x['scope']==scope) for q in qualities]
            for group in ('arm','finger'):
                for key in ('pose_rms_deg','jerk_rms','amplitude_rms'):
                    assert abs(stats['pose'][group][key]-math.sqrt(math.fsum(x['pose'][group][key]**2 for x in old)/2))<1e-8
            assert abs(stats['face']['mouth_jaw']['rmse']-math.sqrt(math.fsum(x['face']['mouth_jaw']['rmse']**2 for x in old)/2))<1e-12
            aggregates.append(dict(variant=variant,scope=scope,statistics=stats))
    full={x['variant']:x['statistics'] for x in aggregates if x['scope']=='complete180'};ref,can=full['reference'],full['candidate'];assert ref['face']==can['face']
    specs=[('Arm RMS','pose','arm','pose_rms_deg'),('Finger RMS','pose','finger','pose_rms_deg'),('Mouth RMSE','face','mouth_jaw','rmse'),('Arm jerk / GT','pose','arm','jerk_over_gt'),('Finger jerk / GT','pose','finger','jerk_over_gt'),('Arm amplitude / GT','pose','arm','amplitude_over_gt'),('Finger amplitude / GT','pose','finger','amplitude_over_gt'),('Arm seam max','pose','arm','seam_step_max_deg'),('Finger seam max','pose','finger','seam_step_max_deg')]
    metrics=[dict(metric=name,reference=ref[section][group][key],candidate=can[section][group][key],change_percent=100*(can[section][group][key]/ref[section][group][key]-1)) for name,section,group,key in specs]
    perclip=[]
    for ci,clip in enumerate(p['clips']):
        for scope in scopes:
            values={variant:context['summarize']([context['samples'](variant,seed,ci,scope) for seed in (144123,244123)]) for variant in ('reference','candidate')};x,y=values['reference'],values['candidate'];assert x['face']==y['face']
            row=dict(clip=clip,scope=scope)
            for group in ('arm','finger'):
                for key,label in [('pose_rms_deg','RMS_deg'),('jerk_over_gt','jerk_over_GT'),('amplitude_over_gt','amplitude_over_GT')]:
                    row['reference_'+group+'_'+label]=x['pose'][group][key];row['candidate_'+group+'_'+label]=y['pose'][group][key]
                row[group+'_RMS_change_percent']=100*(y['pose'][group]['pose_rms_deg']/x['pose'][group]['pose_rms_deg']-1)
            row.update(reference_mouth_RMSE=x['face']['mouth_jaw']['rmse'],candidate_mouth_RMSE=y['face']['mouth_jaw']['rmse']);perclip.append(row)
    pooled={}
    for key in ('sampling','parent_case'):
        total_ref=sum(x['reference_'+key+'_seconds'] for x in timings);total_can=sum(x['candidate_'+key+'_seconds'] for x in timings);pooled[key]=dict(reference_seconds=total_ref,candidate_seconds=total_can,cost_reduction_percent=100*(1-total_can/total_ref),reference_over_candidate=total_ref/total_can)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True);colors=['#59677a','#2478b5'];loc=np.arange(2)
    ax=axes[0,0]
    for offset,variant,label,color in [(-.17,'reference','Joint RK4/50',colors[0]),(.17,'candidate','Expression50 / gesture25',colors[1])]:
        bars=ax.bar(loc+offset,[x[variant+'_sampling_seconds'] for x in timings],width=.34,label=label,color=color);ax.bar_label(bars,fmt='%.2f s',padding=3)
    ax.set_xticks(loc,['Seed144123: R then C','Seed244123: R then C']);ax.set_ylabel('Synchronized sampling seconds');ax.set_ylim(0,max(x['reference_sampling_seconds'] for x in timings)*1.28);ax.legend(fontsize=8);ax.set_title('Both paired observations; cache included')
    ax=axes[0,1];v=[x['change_percent'] for x in metrics[:3]];bars=ax.bar(range(3),v,color=['#b94d4a' if x>0 else '#28856a' for x in v]);ax.bar_label(bars,labels=[f'{x:+.3f}%' for x in v],padding=4);ax.axhline(0,color='#555',lw=.8);ax.set_xticks(range(3),[x['metric'] for x in metrics[:3]]);ax.set_ylabel('Change vs joint50 (%)');ax.set_ylim(min(0,min(v))-.08,max(0,max(v))+.08);ax.set_title('Complete180 pooled physical error\nAll expression bytes preserved for both seeds')
    ax=axes[1,0];fullclip=[x for x in perclip if x['scope']=='complete180'];loc=np.arange(4)
    for offset,group,label,color in [(-.17,'arm','Arm RMS','#b94d4a'),(.17,'finger','Finger RMS','#9c78a8')]:
        v=[x[group+'_RMS_change_percent'] for x in fullclip];bars=ax.bar(loc+offset,v,width=.34,label=label,color=color);ax.bar_label(bars,labels=[f'{x:+.3f}' for x in v],fontsize=8,padding=3)
    ax.axhline(0,color='#555',lw=.8);ax.set_xticks(loc,[x['clip'].split('_')[1].title() for x in fullclip]);ax.set_ylabel('Change vs joint50 (%)');ax.set_title('All four clips retained, pooled over two seeds');ax.legend(fontsize=8);ax.margins(y=.3)
    ax=axes[1,1];loc=np.arange(2)
    for offset,stats,label,color in [(-.17,ref,'Joint50',colors[0]),(.17,can,'Branch50/25',colors[1])]:
        bars=ax.bar(loc+offset,[stats['pose'][g]['jerk_over_gt'] for g in ('arm','finger')],width=.34,label=label,color=color);ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.axhline(1,color='#666',ls='--',lw=.8);ax.set_xticks(loc,['Arm','Finger']);ax.set_ylabel('Local-increment jerk proxy / GT');ax.set_title(f"Continuity cost retained; arm amplitude / GT {can['pose']['arm']['amplitude_over_gt']:.3f}");ax.legend(fontsize=8);ax.margins(y=.2)
    fig.suptitle('Open development validation: 4 clips x 2 seeds, same order\nCorrelated frame support, no CI/noninferiority margin or order-bias elimination',fontsize=13)
    plot=r.OUT/'two_seed_cost_quality_v1.png';assert not plot.exists();fig.savefig(plot,dpi=150);plt.close(fig);budget()
    for x in inputs:r.verify(x)
    report=dict(status='COMPLETE_TWO_SEED_SAME_ORDER_OPEN_VAL_SYNTHESIS',source_snapshot=r.snapshot('assets/summarize_e261_open_val_two_seed_v1.py'),input_snapshots=inputs,figure_binding=r.snapshot(r.NS+'/two_seed_cost_quality_v1.png')['binding'],timing_pairs=timings,pooled_timing_descriptive=pooled,case_row_references=case_refs,retained_case_row_count=48,aggregate_rows=aggregates,metrics=metrics,all12_pooled_clip_scope_rows=perclip,support=dict(clips=4,seeds=2,sequence_slots_per_variant=8,physical_generated_frames_per_variant=1440,unique_GT_frames=720,GT_reused_across_seeds_and_variants=True,windows_and_frames_not_independent=True),complete_expression_bitwise_preserved_both_seeds=True,full_face_statistics_identical=True,same_order_both_seeds=True,order_bias_elimination_claim=False,no_confidence_interval=True,formal_margin='NOT_SET',quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,training_admission='NO_GO',elapsed_seconds=time.monotonic()-start,observed_peak_rss_bytes=regions.peak_rss_bytes())
    print(json.dumps(dict(status=report['status'],binding=r.save('two_seed_summary_v1.json',report),timing_pairs=timings,pooled_timing=pooled,metrics=metrics)))
if __name__=='__main__':main()
