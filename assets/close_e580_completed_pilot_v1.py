"""Close the completed pilot, including source-level adverse cases and immutable correction of its outcome link."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
SELF='assets/close_e580_completed_pilot_v1.py'


def main():
    p.c.framework_free();out=ROOT/p.NS
    publication=p.read(p.NS+'/completed_pilot_publication_v1.json');p.check(publication['summary_binding'])
    score=p.read(p.RUN+'/CPU_score_result_v1.json');gpu=p.read(p.RUN+'/GPU_result_v1.json');actual=p.read(p.RUN+'/continued_actual_outcome_v1.json')
    p.require(score['status']==actual['status']=='PILOT_NOT_PROMISING' and not actual['errors'],'Complete valid negative pilot')
    finals={row['recipe']:row for row in score['source_equal_weight_summaries'] if row['step']==240}
    rows=[]
    for a,b in zip(finals['x0']['sources'],finals['velocity']['sources']):
        p.require(a['clip']==b['clip'],'Identical source order')
        rows.append(dict(clip=a['clip'],pose_ratio=a['pose']/b['pose'],face_ratio=a['face']/b['face']))
    counts=dict(x0_pose_worse_sources=sum(row['pose_ratio']>1 for row in rows),x0_face_better_sources=sum(row['face_ratio']<1 for row in rows),source_count=8)
    p.require(counts['x0_pose_worse_sources']==5 and counts['x0_face_better_sources']==7,'All eight descriptive source results')
    audit=p.save(out,'completed_sourcewise_tradeoff_v1.json',dict(status='DESCRIPTIVE_READBACK_NOT_NEW_SCREEN',rows=rows,counts=counts,
        original_score_binding=p.bind(p.RUN+'/CPU_score_result_v1.json'),frozen_criterion_unchanged=True,
        no_source_or_seed_reselection=True,no_statistical_inference=True,new_GPU_calls=0,optimizer_updates=0))
    report=(ROOT/publication['summary_binding']['path']).read_text('utf8')
    old='../'+Path(p.RUN).name+'/actual_outcome_v1.json';new='../'+Path(p.RUN).name+'/continued_actual_outcome_v1.json'
    p.require(report.count(old)==1,'One historical outcome link needing completed continuation link')
    report=report.replace(old,new)
    extra=['','## 逐源片折中与当前主线判断','',
        '按两个种子先取均值，x0在5/8片的姿态误差更高，在7/8片的脸部误差更低。最明显的姿态退化来自2_scott_0_17_17（约+17.55%）。这些是完整结果的描述性复核，不是重新设门槛、挑样本或统计显著性证据。',
        '', '| 固定监控源片 | 姿态 x0/velocity | 脸部 x0/velocity |','|---|---:|---:|']
    for row in rows:extra.append('| '+row['clip']+' | '+format(row['pose_ratio'],'.7g')+' | '+format(row['face_ratio'],'.7g')+' |')
    extra+=['','预设主指标要求至少5%姿态改善，实际为约2.26%退化，因此短筛明确未通过。脸部约2.95%的改善及活动容限通过不能抵消这一主指标失败。当前不扩训、不推广x0优越性结论；保留velocity作为配方参照，完整记录这次脸部/姿态折中。','',
        '执行器错误和CPU阶段截止均已保留原始记录；修复后完成的是同一固定科学比较，CPU续复核未延长原1800秒绝对截止，也未重跑训练或生成。用户已要求在已授权主线范围内按推荐方案直接处理修复和必要重试，不再反复询问启动或时长。','',
        '[逐源片机器可读复核](completed_sourcewise_tradeoff_v1.json)','']
    with (out/'completed_pilot_summary_zh_v2.md').open('x',encoding='utf8',newline='\n') as stream:stream.write(report+'\n'.join(extra))
    summary_binding=p.bind(p.NS+'/completed_pilot_summary_zh_v2.md')
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md'):
        path=ROOT/name;raw=path.read_bytes();p.require(b'completed_pilot_summary_zh_v1.md' in raw,'Current result link exists '+name)
        path.write_bytes(raw.replace(b'completed_pilot_summary_zh_v1.md',b'completed_pilot_summary_zh_v2.md'))
    p.save(out,'current_handoff_and_result_v4.json',dict(status='COMPLETE_PILOT_NOT_PROMISING_ALL_RESOURCES_CLOSED',
        scientific_status=score['status'],run_namespace=p.RUN,summary_binding=summary_binding,score_binding=p.bind(p.RUN+'/CPU_score_result_v1.json'),
        completed_outcome_binding=p.bind(p.RUN+'/continued_actual_outcome_v1.json'),original_partial_outcome_binding=p.bind(p.RUN+'/actual_outcome_v1.json'),
        exact_counts=gpu['counts'],earlier_failed_attempt_smoke_updates=1,completed_case_count=64,
        prospective_ratios=score['prospective_ratios'],sourcewise_tradeoff_binding=audit,owner_seconds=actual['owner_seconds'],
        original_total_deadline_unchanged=True,all_resources_closed=True,model_or_optimizer_process_running=False,
        automatic_extension=False,default_promotion=False,
        recommendation='Stop enlargement of this pilot and unsupported x0 superiority claim; preserve velocity recipe as comparison and the complete face/pose tradeoff. No new GPU experiment automatically queued.',
        standing_user_instruction='Directly proceed with recommended work and necessary repairs/retries within the authorized research scope; do not repeatedly ask startup/time questions.',
        standing_user_instruction_binding=p.bind(p.NS+'/human_repaired_training_authorization_v1.json')))
    p.save(out,'completed_pilot_publication_v2.json',dict(status='PUBLISHED_COMPLETE_PILOT_WITH_ADVERSE_CASE_READBACK',source_binding=p.bind(SELF),
        previous_publication_binding=p.bind(p.NS+'/completed_pilot_publication_v1.json'),summary_binding=summary_binding,
        handoff_binding=p.bind(p.NS+'/current_handoff_and_result_v4.json'),sourcewise_tradeoff_binding=audit))
    p.c.framework_free();print(json.dumps(dict(status='CLOSED_E580_COMPLETED_PILOT',scientific_status=score['status'],source_counts=counts),ensure_ascii=False))


if __name__=='__main__':main()
