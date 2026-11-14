# -*- coding: utf-8 -*-
"""Document real saved-output localization and capture one workbench check set."""
from pathlib import Path
import base64,hashlib,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e252_solomon_drift_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-solomon-drift-preview.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    d=json.loads((OUT/'drift_metrics_v1.json').read_bytes());v=json.loads((OUT/'render_receipt_v2.json').read_bytes());a=json.loads((OUT/'drift_self_review_v1.json').read_bytes())
    assert d['status']=='COMPLETE_SAVED_OUTPUT_DRIFT_LOCALIZATION' and v['full_video_audio_decode_passed'] and len(a['rows'])==8
    selected=d['selected_case'];case=next(r for r in d['case_rows'] if r['clip']==selected['clip'] and r['seed']==selected['seed'])
    peak=selected['top_blocks'][0];top=selected['top_mouth_channels'];joint=selected['top_arm_joints'];hist=[r for r in d['history_rows'] if r['clip']==selected['clip'] and r['seed']==selected['seed']]
    channel_share=100*sum(r['SSE_excess'] for r in top[:4])/case['mouth_SSE_excess'];block_share=100*peak['mouth_SSE_excess']/case['mouth_SSE_excess'];arm_share=100*joint[0]['SSE_excess_deg2']/sum(r['SSE_excess_deg2'] for r in joint)
    brief=f'Solomon退化已定位：第90–99帧贡献{block_share:.2f}%嘴/颌净新增SSE，左右下唇/微笑四通道贡献{channel_share:.2f}%；真实骨架和原音频12秒并排预览完成。默认50步、训练NO_GO。'
    cases=''.join(f"| {r['clip']} | {r['seed']} | {100*(r['arm_rmse25']/r['arm_rmse50']-1):+.3f}% | {100*(r['mouth_rmse25']/r['mouth_rmse50']-1):+.3f}% | {r['mouth_SSE_excess']:+.8f} |\n" for r in d['case_rows'])
    channels=''.join(f"| {r['channel']} | {r['SSE50']:.8f} | {r['SSE25']:.8f} | {r['SSE_excess']:+.8f} |\n" for r in top[:6])
    blocks=''.join(f"| {r['window_index']} | {r['frame_start']}–{r['frame_end_exclusive']-1} | {r['mouth_RMSE50']:.8f} | {r['mouth_RMSE25']:.8f} | {r['mouth_SSE_excess']:+.8f} |\n" for r in selected['top_blocks'][:4])
    body=f'''# Solomon自身历史退化定位与真实骨架预览

日期：2026-10-13；E-252；D-205；R-2026-10-13-094。

{brief}

## 本轮完成的科学问题

E251已显示25步约两倍效率收益与逐片质量代价。本轮从全部已保存的自身历史配对输出，定位“哪些时间段、表情通道、身体关节贡献了代价”，帮助论文描述长序列效率—质量权衡。只执行CPU分析和可视化，实际模型调用0、CUDA调用0、优化器更新0；没有重新生成、训练、调平滑或修改默认推理。

选择Solomon、seed144123来自上一轮嘴/颌+16.37%的已知结果，是看过结果后的探索性选择，不是预注册检验。四片×两个种子的全部8个配对都保留：128提交块、408表情通道行、376关节行、1440逐帧行、128历史前缀行。首块30帧，后15块各10帧；全部正负SSE贡献都计入。唯一GT跨种子复用，重叠窗/帧/关节不视为独立样本。

## 时间与通道定位

选定配对的嘴/颌全180帧净新增SSE为{case['mouth_SSE_excess']:.8f}，其中最大提交块是window7、第90–99帧，相对片段时间[6.000,6.667)秒，原音频时间[12.667,13.333)秒。该块占净新增SSE的{block_share:.2f}%，单帧最大净新增误差在frame92（片段6.133秒，源音频12.800秒）。块排名按SSE差，未把不等长块的RMSE当作可相加量。

| 窗口 | 提交帧 | 50步嘴/颌RMSE | 25步嘴/颌RMSE | SSE25−SSE50 |
|---:|---|---:|---:|---:|
{blocks}
| 通道 | 50步SSE | 25步SSE | 净新增SSE |
|---|---:|---:|---:|
{channels}
左右mouthLowerDown与mouthSmile共贡献{channel_share:.2f}%的嘴/颌净新增SSE。这是对包含负贡献的净总量所作的分解，不是这些通道占全部误差的比例，也不能据此删除通道或制定新的通过门限。

手臂新增姿态误差主要落在RArm1（原骨架RightForeArm），贡献手臂净新增角度平方误差的{arm_share:.2f}%。预览峰值帧中两个生成器都与GT存在动作差异，不能把25/50之间的小视觉差异当作整体已达GT。

历史前缀的嘴/颌25对50差异，window1为{hist[1]['prefix_mouth_discrepancy_rmse']:.8f}，window7为{hist[7]['prefix_mouth_discrepancy_rmse']:.8f}，window15为{hist[15]['prefix_mouth_discrepancy_rmse']:.8f}。差异随滚动历史增长，但并非每窗单调增长；保存输出不能分离本窗积分步数效应与历史反馈效应，暂不宣称根因。

## 所有配对均保留

| 片段 | 种子 | 25相对50手臂RMS | 25相对50嘴/颌RMSE | 嘴/颌净新增SSE |
|---|---:|---:|---:|---:|
{cases}
同一Solomon在seed244123的嘴/颌变化为负，说明退化不是对该片的无条件结论。未把seed144123筛掉，也未把单片探索结论扩展成总体、泛化或非劣结论。

## 可检查的预览

[12秒带原音频的GT / RK4-50 / RK4-25并排视频](../../{NS}/solomon_gt_50_25_v2.mp4)

![峰值帧真实骨架与表情原系数](../../{NS}/preview_peak_v2.png)

![全部帧误差、带符号提交块贡献与历史前缀差异](../../{NS}/drift_timeline_v2.png)

使用原BVH真实层级、关节偏移及通道顺序，缓存GT与原BVH的SO3旋转最大差{v['original_GT_BVH_alignment_max_deg']:.3g}°；0.001°仅为数值对齐容差。三个版本统一固定原首个对齐帧的根、腿和其他未建模关节，保持共同投影和画面范围，替换模型实际输出的141旋转通道。骨架不是完整走位/全身真实性评价。表情展示原系数，不裁剪、不重新平滑、不渲染面部网格；不能据此宣称感知质量或口型同步通过。

音频来自原WAV，从100/15秒截取12秒。ffprobe逐帧解码180帧、15fps、12秒，视频与音频完整解码通过。作者查看峰值PNG和完整误差图；v1底部标签拥挤，v2仅增加画布与底部留白，原v1及冻结源文件保留。分析{d['elapsed_seconds']:.3f}秒/峰值RSS{d['peak_rss_bytes']}字节；两次渲染分别11.625/10.234秒，v2峰值RSS{v['peak_rss_bytes']}字节。CPU时间/RSS为观测检查，无OS硬超时或硬内存保证；原30秒分析/180秒渲染/2GiB RSS/32MiB输出约束未放宽。

## 复算与下一项

从原提交数组用标量残差平方和math.fsum复算全部表情通道，核对逐帧/块/通道的带符号SSE守恒，8配对均通过；全部手臂和嘴/颌完整链RMS与E251冻结评分一致。作者自检，independent_review=false，不冒称独立复核。旧原件raw SHA/id5保持，正式正文仍原88504字节/SHA。

下一项提出window7、seed144130的2×2历史交换：行是50/25步求解器，列是已保存50/25步的20帧历史，固定原batch4条件窗与随机流。四格预计600次真实field调用、零更新，先要求两个对角格完整窗口逐位重现E251，再解释非对角格。该设计只提出，尚未签发运行授权/执行协议，本轮未运行；它将区分固定历史下步数效应、固定求解器下历史效应及交互，仍是已见开发样本的局部诊断。

保留RK4/50默认、quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET；完整梯度科学完成0/2、训练NO_GO。论文可用作探索性失效定位与后续受控消融的依据，不能写成已修复退化、无损加速或正式非劣。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[全部定位统计](../../{NS}/drift_metrics_v1.json)、[作者复算](../../{NS}/drift_self_review_v1.json)、[预览回执](../../{NS}/render_receipt_v2.json)、[拟议2×2设计](../../{NS}/next_cross_history_design_v1.json)。
'''
    path=ROOT/RECORD;assert not path.exists();path.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E252 CPU实测**：'+brief+'见[R094](records/2026-10-13-solomon-drift-preview.md)。\n\n- [x] P1 完成全部8配对的时间/通道/关节退化定位、带符号SSE复算和真实BVH/原音频预览；仅提出2×2历史交换，不启动GPU或训练。')
    table('paper-workbench/experiments.md','| E-252 | Solomon保存链退化定位与真实骨架预览 | CPU；四片两种子全保留，128块/408通道/376关节；模型调用0 | frame90–99贡献嘴/颌净新增SSE31.60%，下唇/微笑四通道93.87%；12秒原音频预览 | [R094](records/2026-10-13-solomon-drift-preview.md)、[drift](../'+NS+'/drift_metrics_v1.json) | 事后探索定位；未证明根因或非劣 | CPU分析/预览完整；下一项2×2历史交换仅拟议；默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-094 | 2026-10-13 | [Solomon退化定位与真实骨架预览](2026-10-13-solomon-drift-preview.md) | E-252；D-205 | 全8配对保留、带符号SSE复算、原音频预览；作者自检、训练NO_GO |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-205：保留例外，以历史交换区分步数与反馈\n\n'+brief+' 定位是看过结果后的开发探索，不能据此裁掉通道、片段或修改门限。下一项为window7/seed144130的2×2历史交换，对角格先逐位复现；只提出设计，未签发运行协议。默认50步、完整梯度0/2与训练NO_GO保持。见[R094](records/2026-10-13-solomon-drift-preview.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E252 CPU实测**：'+brief+'见[当前记录]('+RECORD+')。')
    print(json.dumps(dict(status='DOCUMENTED_E252_EXPLORATORY_LOCALIZATION',brief=brief),ensure_ascii=False))
def workbench():
    output=ROOT/'logs/e252_workbench_cli_raw_20261013.json';assert not output.exists();results=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=r.returncode)
        for kind,raw in (('stdout',r.stdout),('stderr',r.stderr)):
            row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        results.append(row)
    with output.open('xb') as f:f.write((json.dumps(results,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(status='CAPTURED_WORKBENCH_ONCE',exit_codes=[r['exit_code'] for r in results],status_output=results[1]['stdout_text'],check_output=results[2]['stdout_text']),ensure_ascii=False))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    else:raise ValueError('Explicit documentation or workbench mode required')
