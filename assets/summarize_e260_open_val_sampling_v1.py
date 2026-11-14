# -*- coding: utf-8 -*-
"""Scientific figure and descriptive summary of the one frozen open-val pair."""
from pathlib import Path
import hashlib,importlib.util,json,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e260_runner',ROOT/'assets/probe_e260_open_val_sampling_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT
def main():
    start=time.monotonic();p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');q=r.load('quality_metrics_v1.json');audit=r.load('actual_self_review_v1.json')
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and q['complete_expression_bitwise_equal'] and audit['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT'
    variants={x['variant']:x for x in a['results']};ref,can=variants['reference'],variants['candidate']
    complete={x['variant']:x['statistics'] for x in q['aggregate_rows'] if x['scope']=='complete180'};baseline,candidate=complete['reference'],complete['candidate'];assert baseline['face']==candidate['face']
    def change(x,y):return 100*(y/x-1) if x else None
    specs=[('Arm RMS','pose','arm','pose_rms_deg'),('Finger RMS','pose','finger','pose_rms_deg'),('Mouth RMSE','face','mouth_jaw','rmse'),('Arm jerk / GT','pose','arm','jerk_over_gt'),('Finger jerk / GT','pose','finger','jerk_over_gt'),('Arm seam max','pose','arm','seam_step_max_deg'),('Finger seam max','pose','finger','seam_step_max_deg'),('Arm amplitude / GT','pose','arm','amplitude_over_gt')]
    metrics=[dict(metric=name,reference=baseline[section][group][key],candidate=candidate[section][group][key],change_percent=change(baseline[section][group][key],candidate[section][group][key])) for name,section,group,key in specs]
    cliprows=[]
    for clip in p['clips']:
        for scope in ('complete180','cold30','continuation150'):
            rows={x['variant']:x['statistics'] for x in q['case_rows'] if x['clip']==clip and x['scope']==scope};x,y=rows['reference'],rows['candidate']
            assert x['face']==y['face']
            cliprows.append(dict(clip=clip,scope=scope,reference_arm_RMS_deg=x['pose']['arm']['pose_rms_deg'],candidate_arm_RMS_deg=y['pose']['arm']['pose_rms_deg'],arm_change_percent=change(x['pose']['arm']['pose_rms_deg'],y['pose']['arm']['pose_rms_deg']),reference_finger_RMS_deg=x['pose']['finger']['pose_rms_deg'],candidate_finger_RMS_deg=y['pose']['finger']['pose_rms_deg'],finger_change_percent=change(x['pose']['finger']['pose_rms_deg'],y['pose']['finger']['pose_rms_deg']),reference_mouth_RMSE=x['face']['mouth_jaw']['rmse'],candidate_mouth_RMSE=y['face']['mouth_jaw']['rmse'],mouth_change_percent=0.0,reference_arm_jerk_over_GT=x['pose']['arm']['jerk_over_gt'],candidate_arm_jerk_over_GT=y['pose']['arm']['jerk_over_gt'],reference_finger_jerk_over_GT=x['pose']['finger']['jerk_over_gt'],candidate_finger_jerk_over_GT=y['pose']['finger']['jerk_over_gt']))
    saving=100*(1-can['sampling_seconds']/ref['sampling_seconds']);parent_saving=100*(1-can['parent_case_seconds']/ref['parent_case_seconds'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True);colors=['#59677a','#2478b5']
    ax=axes[0,0];pos=np.arange(2)
    for i,(row,color,label) in enumerate([(ref,colors[0],'Joint RK4/50'),(can,colors[1],'Expression50 / gesture25')]):
        bars=ax.bar(pos+(i-.5)*.34,[row['sampling_seconds'],row['parent_case_seconds']],width=.34,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f s',padding=3)
    ax.set_xticks(pos,['Synchronized sampling','Parent case']);ax.set_ylabel('Seconds');ax.set_ylim(0,max(ref['parent_case_seconds'],can['parent_case_seconds'])*1.22);ax.legend(loc='upper left',fontsize=8)
    ax.set_title(f'One fresh paired run: sampling -{saving:.2f}%, parent -{parent_saving:.2f}%')
    ax=axes[0,1];values=[x['change_percent'] for x in metrics[:3]];bars=ax.bar(range(3),values,color=['#b94d4a' if x>0 else '#28856a' for x in values]);ax.bar_label(bars,labels=[f'{x:+.3f}%' for x in values],padding=4);ax.axhline(0,color='#555',lw=.8)
    ax.set_xticks(range(3),[x['metric'] for x in metrics[:3]]);ax.set_ylabel('Change vs joint50 (%)');ax.set_title('Complete180 physical error; all expression bytes identical');ax.margins(y=.3)
    ax=axes[1,0];full=[x for x in cliprows if x['scope']=='complete180'];pos=np.arange(4)
    for shift,key,label,color in [(-.17,'arm_change_percent','Arm RMS','#b94d4a'),(.17,'finger_change_percent','Finger RMS','#9c78a8')]:
        bars=ax.bar(pos+shift,[x[key] for x in full],width=.34,label=label,color=color);ax.bar_label(bars,labels=[f'{x[key]:+.2f}' for x in full],fontsize=8,padding=3)
    ax.axhline(0,color='#555',lw=.8);ax.set_xticks(pos,[x['clip'].split('_')[1].title() for x in full]);ax.set_ylabel('Change vs joint50 (%)');ax.set_title('All four clips retained; same seen speakers');ax.legend(fontsize=8);ax.margins(y=.25)
    ax=axes[1,1];pos=np.arange(2)
    for i,(stats,color,label) in enumerate([(baseline,colors[0],'Joint50'),(candidate,colors[1],'Branch50/25')]):
        values=[stats['pose'][group]['jerk_over_gt'] for group in ('arm','finger')];bars=ax.bar(pos+(i-.5)*.34,values,width=.34,color=color,label=label);ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.axhline(1,color='#666',ls='--',lw=.8);ax.set_xticks(pos,['Arm','Finger']);ax.set_ylabel('Jerk proxy RMS / GT');ax.set_title('Local-increment proxy, not a covariant derivative');ax.legend(fontsize=8);ax.margins(y=.2)
    fig.suptitle('Open development validation: 4 clips x 1 seed, 16 own-history windows\nNo GT prefix or postprocessing; correlated support, no CI or noninferiority margin',fontsize=13)
    figure=OUT/'cost_quality_v1.png';assert not figure.exists();fig.savefig(figure,dpi=150);plt.close(fig)
    inputs=[r.snapshot(NS+'/'+name) for name in ('protocol_v1.json','actual_outcome_v1.json','quality_metrics_v1.json','actual_self_review_v1.json','reference_handoff_v1.json')]
    result=dict(status='COMPLETE_ONE_SEED_OPEN_VAL_COST_QUALITY_SUMMARY',input_snapshots=inputs,source_snapshot=r.snapshot('assets/summarize_e260_open_val_sampling_v1.py'),figure_binding=r.snapshot(NS+'/cost_quality_v1.png')['binding'],sampling_cost_reduction_percent=saving,sampling_reference_over_candidate=ref['sampling_seconds']/can['sampling_seconds'],parent_case_cost_reduction_percent=parent_saving,parent_case_reference_over_candidate=ref['parent_case_seconds']/can['parent_case_seconds'],reference_sampling_seconds=ref['sampling_seconds'],candidate_sampling_seconds=can['sampling_seconds'],reference_parent_case_seconds=ref['parent_case_seconds'],candidate_parent_case_seconds=can['parent_case_seconds'],metrics=metrics,all12_clip_scope_rows=cliprows,full_face_statistics_identical=True,complete_expression_bitwise_equal=True,fresh_original50_reference_created=True,old_train_replay_used=False,case_rows_retained_binding=r.snapshot(NS+'/quality_metrics_v1.json')['binding'],retained_case_row_count=24,aggregate_row_count=6,support=q['support'],no_confidence_interval=True,formal_margin='NOT_SET',fixed_order_one_seed=True,unseen_speaker_or_independent_test_claim=False,independent_review=False,optimizer_updates=0,model_calls=0,cuda_calls=0,training_admission='NO_GO',elapsed_seconds=time.monotonic()-start)
    assert result['elapsed_seconds']<30
    b=r.save('comparison_summary_v1.json',result)
    print(json.dumps(dict(status=result['status'],binding=b,sampling_reduction_percent=saving,parent_reduction_percent=parent_saving,metrics=metrics)))
if __name__=='__main__':main()
