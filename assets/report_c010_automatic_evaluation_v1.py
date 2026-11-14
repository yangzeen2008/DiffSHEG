"""Automatic development report from bound existing scores; no model or human input."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import math
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_AUDIT=ROOT/'logs/e584_existing_three_arm_comparison_20261021/three_arm_descriptive_comparison_v1.json'
PARTS=('left_arm','left_fingers','right_arm','right_fingers')


def read(path): return json.loads(path.read_text('utf8'))
def bind(path):
    raw=path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def require(condition,message):
    if not condition: raise ValueError(message)
def save(path,value):
    with path.open('x',encoding='utf8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def mean(values): return statistics.fmean(values)
def ratio(a,b): return a/b if b else (1. if not a else None)
def finite_nonnegative(value): return type(value) in (int,float) and math.isfinite(value) and value>=0


def prepare(audit):
    require(isinstance(audit.get('case_bindings'),list),'missing bound score list')
    rows={};bindings={}
    for b in audit['case_bindings']:
        path=ROOT/b['path'];require(bind(path)==b,'score binding changed: '+b['path'])
        require(b['path'] not in bindings,'duplicate score path')
        c=read(path);key=(c['recipe'],c['step'],c['seed'],c['source_index'])
        require(key not in rows,'duplicate recipe/step/seed/source')
        require(c['raw_output_unchanged'] and c['source_role']=='EXPOSED_DEVELOPMENT','unexpected source role')
        require(len(c['native173'])==173 and all(finite_nonnegative(v) for v in c['native173'].values()),'native173 schema/value')
        require(finite_nonnegative(c['pose_RMS_radians']) and finite_nonnegative(c['face_RMSE_coefficients']),'primary metrics')
        require(set(c['activity_log_distance'])==set(PARTS),'activity coverage')
        require(all(v is None or finite_nonnegative(v) for v in c['activity_log_distance'].values()),'activity values')
        c['_binding']=b;rows[key]=c;bindings[b['path']]=b
    require(len(rows)==audit['case_count']==96,'expected complete existing96, do not drop failed/missing cases')
    recipes=sorted({k[0] for k in rows});steps=sorted({k[1] for k in rows});seeds=sorted({k[2] for k in rows});sources=sorted({k[3] for k in rows})
    require(recipes==['velocity','x0','zero'] and steps==[0,240] and len(seeds)==2 and len(sources)==8,'wrong study family or coverage')
    metric_names=None
    for recipe in recipes:
        for step in steps:
            for source in sources:
                subset=[rows[recipe,step,seed,source] for seed in seeds]
                require(len({c['clip'] for c in subset})==1,'clip mismatch within source')
                for c in subset:
                    names=set(c['native173'])
                    if metric_names is None:metric_names=names
                    require(names==metric_names,'metric identity mismatch')
    for source in sources:
        require(len({c['clip'] for k,c in rows.items() if k[3]==source})==1,'source labels not paired')
    return rows,bindings,recipes,steps,seeds,sources


def summarize(rows,recipes,steps,seeds,sources):
    groups=[]
    for recipe in recipes:
        for step in steps:
            per_source=[]
            for source in sources:
                subset=[rows[recipe,step,seed,source] for seed in seeds]
                activity={part:(mean([c['activity_log_distance'][part] for c in subset])
                                if all(c['activity_log_distance'][part] is not None for c in subset) else None) for part in PARTS}
                per_source.append(dict(source_index=source,clip=subset[0]['clip'],
                    pose=mean([c['pose_RMS_radians'] for c in subset]),face=mean([c['face_RMSE_coefficients'] for c in subset]),activity=activity,
                    native173={metric:mean([c['native173'][metric] for c in subset]) for metric in subset[0]['native173']},
                    max_adjacent_joint_angle_deg=max(c['original_metrics']['max_adjacent_angle_radians']['prediction']['full'][part]
                        for c in subset for part in ('left_arm','right_arm','left_fingers','right_fingers'))*180/math.pi,
                    score_files=[c['_binding']['path'] for c in subset]))
            groups.append(dict(recipe=recipe,step=step,source_count=len(per_source),generation_seed_count=len(seeds),
                pose_RMS_radians=mean([s['pose'] for s in per_source]),face_RMSE_coefficients=mean([s['face'] for s in per_source]),
                activity_log_distance={part:(mean([s['activity'][part] for s in per_source])
                    if all(s['activity'][part] is not None for s in per_source) else None) for part in PARTS},sources=per_source))
    return groups


def build_report(audit_path,out):
    began=time.monotonic();audit=read(audit_path)
    rows,bindings,recipes,steps,seeds,sources=prepare(audit)
    require(not out.exists(),'output directory exists: choose a new report path; never overwrite past scores')
    out.mkdir(parents=True)
    save(out/'report_plan_v1.json',dict(status='EXISTING_SCORE_REPORT_ONLY',source_audit=bind(audit_path),score_bindings=list(bindings.values()),
        scope='Existing E584 complete96 scores only. No rescoring motion arrays, new metric definitions, source selection, model call or training.',
        aggregation='Mean two generation seeds within each source, then equal eight sources, separately by recipe and0/240endpoint. No cross-model-family, cross-unit sum or winner tuning.',
        decision='Carry existing E580/E583 screens; report raw objective differences. No invented universal quality score, naturalness/coordination verdict or training admission.'))
    groups=summarize(rows,recipes,steps,seeds,sources)
    for group in groups:
        old=audit['all_arms'][group['recipe']][str(group['step'])]
        require(abs(group['pose_RMS_radians']-old['pose'])<1e-12 and abs(group['face_RMSE_coefficients']-old['face'])<1e-12,'aggregate mismatch with frozen E584')
    by={(g['recipe'],g['step']):g for g in groups};comparisons=[];flags=[]
    for numerator,denominator in (('velocity','zero'),('x0','zero'),('x0','velocity')):
        a,b=by[numerator,240],by[denominator,240];native=[]
        for name in a['sources'][0]['native173']:
            va=mean([s['native173'][name] for s in a['sources']]);vb=mean([s['native173'][name] for s in b['sources']])
            native.append(dict(metric=name,numerator=va,denominator=vb,ratio=ratio(va,vb),numerically_higher=va>vb))
        per_source=[]
        for sa,sb in zip(a['sources'],b['sources']):
            require(sa['source_index']==sb['source_index'],'source pairing')
            check=[]
            if sa['pose']>sb['pose']:check.append('pose_error_higher')
            if sa['face']>sb['face']:check.append('face_error_higher')
            for part in PARTS:
                if sa['activity'][part] is not None and sb['activity'][part] is not None and sa['activity'][part]>sb['activity'][part]:
                    check.append(part+'_amplitude_match_distance_higher')
            record=dict(comparison=numerator+'_over_'+denominator,source_index=sa['source_index'],clip=sa['clip'],
                pose_ratio=ratio(sa['pose'],sb['pose']),face_ratio=ratio(sa['face'],sb['face']),review_flags=check)
            per_source.append(record)
            if check:flags.append(record)
        comparisons.append(dict(name=numerator+'_over_'+denominator,pose_ratio=ratio(a['pose_RMS_radians'],b['pose_RMS_radians']),
            face_ratio=ratio(a['face_RMSE_coefficients'],b['face_RMSE_coefficients']),native173=native,sourcewise=per_source))
    result=dict(status='AUTOMATIC_DEVELOPMENT_REPORT_FROM_EXISTING_SCORES',case_count=len(rows),groups=groups,comparisons=comparisons,
        review_flags=flags,original_screen_statuses=dict(E580=audit['original_E580_status'],E583=audit['original_E583_status']),
        subjective_naturalness='NOT_MEASURED',cross_modal_coordination='NOT_ESTABLISHED',new_AI_judge_ratings=0,new_human_ratings=0,
        important_units='Native173 contains different physical units. No sum/ranking by heterogeneous errors. Target derivative error is not self-motion jitter. Peak-angle reductions can reflect less movement; always inspect amplitude.',
        coverage='8 exposed clips /4speakers /2generation seeds /1training initialization. These are development outputs, not independent96people or a population result.',
        new_model_calls=0,new_updates=0,new_motion_scores=0,default_changed=False,seconds=time.monotonic()-began)
    save(out/'automatic_report_v1.json',result)
    esc=html.escape
    lines=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>自动开发评价报告</title><style>body{max-width:1300px;margin:32px auto;padding:0 20px;font:16px/1.6 system-ui;background:#f5f7fa;color:#172536}table{border-collapse:collapse;width:100%;margin:18px 0;background:white}td,th{padding:10px;border:1px solid #c9d3df;text-align:left}small{color:#53657b}h1{font-size:28px}.note{padding:16px;background:#e8eff9}details{margin:14px 0}</style>',
        '<h1>自动开发评价：已有三组配方</h1><p class="note">无需问卷或新模型调用。直接复用96例、每例173项既有评分。旧短筛结论保持；本报告没有测量主观自然度或证实协调收益。</p>',
        '<h2>固定终点：先种子后源片平均</h2><table><tr><th>配方</th><th>姿态 RMS / rad</th><th>脸部 RMSE</th><th>左臂幅度距离</th><th>左手指幅度距离</th><th>右臂幅度距离</th><th>右手指幅度距离</th></tr>']
    for recipe in recipes:
        g=by[recipe,240];cells=[recipe,f"{g['pose_RMS_radians']:.6f}",f"{g['face_RMSE_coefficients']:.6f}"]+[f"{g['activity_log_distance'][p]:.6f}" if g['activity_log_distance'][p] is not None else '未定义' for p in PARTS]
        lines.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
    lines.append('</table><p>幅度距离表示与GT强度的匹配差异，越小越接近该配对GT；不等于自然度。不同单位不合成为一个总分。</p><h2>逐片自动提示</h2><p>比例大于1表示对应误差更高。提示是客观数值差异，不是人工偏好、统计显著性或模型淘汰标准。</p>')
    for comp in comparisons:
        lines.append('<details open><summary>'+esc(comp['name'])+'</summary><table><tr><th>源片</th><th>姿态比</th><th>脸部比</th><th>需检查项</th></tr>')
        for s in comp['sourcewise']:
            lines.append('<tr><td>'+esc(s['clip'])+'</td><td>'+f"{s['pose_ratio']:.4f}"+'</td><td>'+f"{s['face_ratio']:.4f}"+'</td><td>'+esc(', '.join(s['review_flags']) or '这几项无数值退步')+'</td></tr>')
        lines.append('</table></details>')
    lines.append('<h2>查看完整173项</h2><p>每项保留原名称、物理单位、接缝/段内支持，见同目录 automatic_report_v1.json。原始评分路径也逐片保留。</p><p>原E580/E583：PILOT_NOT_PROMISING。1个训练初态、8开发片、2生成种子；没有新增评分、模型调用或训练。人工反馈可选，不阻塞自动开发报告。</p>')
    with (out/'report.html').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    for b in bindings.values():require(bind(ROOT/b['path'])==b,'input changed during export')
    save(out/'receipt_v1.json',dict(status='REPORT_EXPORT_VERIFIED',source_audit_binding=bind(audit_path),case_bindings=list(bindings.values()),
        output_bindings=[bind(out/n) for n in ('report_plan_v1.json','automatic_report_v1.json','report.html')],
        primary_aggregates_match_frozen_E584=True,score_files_unchanged=96,new_scores=0,new_model_calls=0,new_updates=0,
        human_input_required=False,browser_runtime_tested=False,seconds=time.monotonic()-began))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=DEFAULT_AUDIT)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    try:result=build_report(args.audit.resolve(),args.out.resolve())
    except (ValueError,OSError,KeyError) as exc:parser.exit(2,f'REPORT_REJECTED: {exc}\n')
    print(json.dumps(dict(status=result['status'],cases=result['case_count'],new_model_calls=0,new_updates=0,
        comparisons=[dict(name=c['name'],pose_ratio=c['pose_ratio'],face_ratio=c['face_ratio']) for c in result['comparisons']]),indent=2))


if __name__=='__main__':main()
