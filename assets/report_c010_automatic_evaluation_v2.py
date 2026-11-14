"""Add missing self-motion diagnostics to the existing automatic report; no generation."""
from pathlib import Path
import argparse
import html
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as previous


def build(out):
    began=time.monotonic();audit=previous.read(previous.DEFAULT_AUDIT)
    previous.require(previous.bind(previous.DEFAULT_AUDIT)['sha256']=='f16c5f26832fbe1246adfbe218630995e0f6cb9ddb183685c56096137f2f27ca','Original fixed study identity')
    rows,bindings,recipes,steps,seeds,sources=previous.prepare(audit)
    previous.require(not out.exists() and out.is_relative_to(ROOT/'logs'),'New logs output namespace required')
    captures=[];terminal=[];meta={}
    for recipe in recipes:
        for seed in seeds:
            first=rows[recipe,240,seed,0]['_binding']
            gpu_path=(ROOT/first['path']).parent.parent/'GPU_result_v1.json'
            gpu=previous.read(gpu_path);meta[gpu_path]=previous.bind(gpu_path)
            capture=next(r for r in gpu['evaluations'] if r['recipe']==recipe and r['step']==240 and r['seed']==seed)
            previous.require(previous.bind(ROOT/capture['binding']['path'])==capture['binding'],'Original capture binding')
            captures.append(dict(recipe=recipe,seed=seed,binding=capture['binding']))
            for index in sources:
                terminal.append(dict(recipe=recipe,seed=seed,source_index=index,binding=rows[recipe,240,seed,index]['_binding']))
    old_plan=previous.read(ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')
    scoring=old_plan['banks']['monitor_scoring'];platform=old_plan['platform_binding']
    code=[previous.bind(ROOT/p) for p in ('assets/report_c010_automatic_evaluation_v2.py','assets/c010_self_motion_report_worker_v1.py',
        'assets/report_c010_automatic_evaluation_v1.py','utils/rollout_objectives.py','datasets/rotation_converter.py',
        'datasets/beat_bvh_layout.py','utils/deployment_contract.py','assets/c010_known_expression_pair_protocol_v1.py')]
    original_sources={b['path']:b for b in old_plan['source_bindings']}
    for b in code:
        if b['path'] in original_sources:previous.require(b==original_sources[b['path']],'Physical method/source unchanged')
    out.mkdir();plan=dict(status='REPORT_FIELD_EXTENSION_NOT_NEW_MECHANISM',captures=captures,terminal_scores=terminal,
        scoring_bank=scoring,platform_binding=platform,source_audit_binding=previous.bind(previous.DEFAULT_AUDIT),
        input_bindings=list({b['path']:b for b in code+list(meta.values())+[scoring,platform,previous.bind(previous.DEFAULT_AUDIT)]+[c['binding'] for c in captures]+list(bindings.values())}.values()),
        external_worker_timeout_seconds=60,worker_cooperative_seconds=50,worker_RSS_bytes=2<<30,
        selection='All3 recipes at frozen step240, all8 sources and2 seeds; no closed ablation candidate, no initial checkpoint, no extra model calls.',
        no_training=True,no_default_or_gate_change=True)
    previous.save(out/'self_motion_plan_v1.json',plan)
    env=previous.read(ROOT/old_plan['environment_binding']['path'])
    try:
        result=subprocess.run([sys.executable,'-I','-S','-B','-X','utf8',str(ROOT/'assets/c010_self_motion_report_worker_v1.py'),
            '--plan',str(out/'self_motion_plan_v1.json')],cwd=ROOT,
            env=dict(os.environ,**env['expected_CPU'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            capture_output=True,text=True,encoding='utf8',timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
        for name,value in [('CPU_stdout.txt',result.stdout),('CPU_stderr.txt',result.stderr)]:
            with (out/name).open('x',encoding='utf8') as stream:stream.write(value)
        previous.require(result.returncode==0,'CPU report worker failed; see preserved stderr')
        receipt=previous.read(out/'CPU_sidecar_receipt_v1.json');sidecar=previous.read(out/'physical_self_motion_v1.json')
        previous.require(receipt['case_count']==48 and receipt['paired_error_parity_checks']==3456 and not receipt['CUDA_initialized'],'Complete CPU sidecar')
        previous.build_report(previous.DEFAULT_AUDIT,out/'original_objective_report')
        top=dict(status='AUTOMATIC_DEVELOPMENT_REPORT_V2_WITH_SELF_MOTION',
            original_objective_report_binding=previous.bind(out/'original_objective_report/automatic_report_v1.json'),
            self_motion_binding=previous.bind(out/'physical_self_motion_v1.json'),
            semantics='Target-difference error, self-motion magnitude and amplitude remain separate; no composite/AI judge or quality promotion.',
            old_screen_statuses_unchanged=True,closed_known_expression_candidate_remains_closed=True,
            subjective_naturalness='NOT_MEASURED',cross_modal_coordination='NOT_ESTABLISHED',model_calls=0,optimizer_updates=0)
        previous.save(out/'automatic_report_v2.json',top)
        esc=html.escape
        lines=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>自动开发评价 v2：误差与自身运动分开</title><style>body{max-width:1300px;margin:30px auto;padding:0 18px;font:16px/1.6 system-ui;color:#172536;background:#f6f8fb}table{border-collapse:collapse;width:100%;background:white;margin:18px 0}th,td{padding:10px;border:1px solid #bbc9d8;text-align:left}.note{padding:16px;background:#e4edf8}</style>',
          '<h1>自动开发评价 v2</h1><p class="note">复用既有计算方法，补齐当前48份终点输出的自身运动量。没有生成新动作、追加训练或更改旧评分。</p>',
          '<p>三个量分别看：①与GT的匹配误差；②预测动作自身速度/高阶变化；③活动幅度。jerk误差大不等于自身抖动大；自身jerk大也不能独自判定不自然。</p>',
          '<p><a href="original_objective_report/report.html">查看完整原96例×173项误差报告及逐片提示</a> · 同目录JSON保留全部逐片字段和支持端点。</p>',
          '<h2>当前三组：自身运动RMS / GT RMS</h2><p>先在每个源片内平均两个种子的能量，再等权平均8源片，最后开方。不是逐例比值的平均；比例仅描述数值大小，不是质量分数或阈值。</p>',
          '<table><tr><th>配方</th><th>关节组</th><th>自身速度/GT</th><th>段内自身jerk/GT</th><th>接缝自身jerk/GT</th><th>段内高于GT的源片数</th></tr>']
        for summary in sidecar['summaries']:
            for group in ('left_arm','right_arm','left_fingers','right_fingers'):
                m=summary['measurements'];keys=[f'gesture_velocity/full/{group}',f'gesture_jerk/interior/{group}',f'gesture_jerk/seam/{group}']
                cells=[summary['recipe'],group]+['未解析' if m[k]['RMS_ratio'] is None else f"{m[k]['RMS_ratio']:.3f}" for k in keys]+[str(m[keys[1]]['source_means_numerically_above_GT'])+'/8']
                lines.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in cells)+'</tr>')
        lines += ['</table><h2>物理约定和边界</h2>',
          '<p>角速度为前一帧关节局部坐标中的SO(3)主对数；加速度和jerk对这些分量直接差分，没有平行运输。它们不是世界空间或协变角加速度。原姿态/幅度评分和表情51通道保持独立。</p>',
          '<p>首窗与后续窗只取原唯一60提交帧；接缝为30/40/50，jerk跨缝9个端点、段内48个。低于数值分辨率的GT参考不强行除法，保留绝对RMS。</p>',
          '<p>8个已暴露开发源片、4说话人、2生成种子、1个训练初态；没有独立泛化、自然度或协调性结论。人工输入不是生成报告的前提。</p>']
        with (out/'report.html').open('x',encoding='utf8') as stream:stream.write('\n'.join(lines))
        for b in plan['input_bindings']:previous.require(previous.bind(ROOT/b['path'])==b,'Preserved input after export')
        previous.save(out/'receipt_v2.json',dict(status='PASS_AUTOMATIC_REPORT_V2',worker_exit_code=0,worker_completed_and_reaped=True,
            old_score_files_unchanged=96,old_raw_outputs_unchanged=6,new_output_samples=0,
            new_self_motion_field_sets=48,new_model_calls=0,new_GPU_calls=0,optimizer_updates=0,
            browser_runtime_tested=False,seconds=time.monotonic()-began,
            output_bindings=[previous.bind(out/name) for name in ('automatic_report_v2.json','physical_self_motion_v1.json','CPU_sidecar_receipt_v1.json','report.html')]))
        print(json.dumps(dict(status='PASS_AUTOMATIC_REPORT_V2',cases=48,seconds=time.monotonic()-began,
            model_calls=0,optimizer_updates=0,summaries=[dict(recipe=s['recipe'],interior_self_jerk_ratios={g:s['measurements'][f'gesture_jerk/interior/{g}']['RMS_ratio'] for g in previous.PARTS}) for s in sidecar['summaries']]),ensure_ascii=False))
    except BaseException as exc:
        previous.save(out/'failure_v2.json',dict(type=type(exc).__name__,message=str(exc),model_calls=0,optimizer_updates=0,automatic_retry=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();build(args.out.resolve())
