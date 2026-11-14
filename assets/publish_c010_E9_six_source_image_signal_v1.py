# -*- coding: utf-8 -*-
"""Recompute descriptive summaries, bind inspected figures and publish CPU handoff."""
from pathlib import Path
import hashlib,itertools,json,math
import numpy as np
import psutil
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_image_signal_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-six-source-image-signal.md'

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def same(a,b,tol=1e-10):assert abs(a-b)<=tol,(a,b)
def rms(values):return math.sqrt(sum(v*v for v in values)/len(values))
def gone(p):
    try:return psutil.Process(p['pid']).create_time()!=p['birth']
    except psutil.NoSuchProcess:return True

def main():
    r=read(NS+'/result_v1.json');fig=read(NS+'/figure_receipt_v1.json')
    assert r['status']=='COMPLETE_SIX_SOURCE_FIXED_ROI_IMAGE_SIGNAL_AND_CODEC_READBACK'
    assert (r['raw_PNGs_read'],r['decoded_MP4_frames'],r['source_clips'],r['speaker_count'])==(2880,720,6,4)
    assert r['all60_frames_all_six_clips_retained'] and r['previous_Wayne22_numeric_regression_passed']
    m=read(r['manifest_binding']['path']);old=read('logs/c010_E9_six_source_material_delivery_20261021/current_handoff_and_result_v1.json')
    checked={}
    bindings=r['input_bindings']+m['input_bindings']+old['protected_bindings']
    bindings += [r[k] for k in ('execution_plan_binding','manifest_binding','arrays_binding','process_binding')]
    bindings += [fig[k] for k in ('result_binding','arrays_binding','script_binding')]+fig['figure_bindings']
    for b in bindings:
        assert bind(b['path'])==b,b['path'];checked[b['path']]=b
    regions=('body_full','face_view_full','near_face_fixed')
    stages=('raw','decoded','codec_contrast_residual');effects=('expression','gesture')
    rows=r['per_frame_contrasts'];codec=r['per_frame_codec_errors']
    assert len(rows)==12960 and len(codec)==4320
    key=lambda x:tuple(x[k] for k in ('source_index','frame','region','stage','effect','pair'))
    expected=set(itertools.product(range(6),range(1,61),regions,stages,effects,range(2)))
    assert len({key(x) for x in rows})==len(rows) and {key(x) for x in rows}==expected
    ck=lambda x:tuple(x[k] for k in ('source_index','frame','region','expression_index','gesture_index'))
    assert len({ck(x) for x in codec})==len(codec)
    assert {ck(x) for x in codec}==set(itertools.product(range(6),range(1,61),regions,range(2),range(2)))
    for x in rows+codec:
        for k in ('RMSE_RGB8','MAE_RGB8','max_absolute_channel_RGB8'):assert math.isfinite(x[k]) and x[k]>=0
    for s in r['sources']:
        for q in s['summary']:
            for stage,effect in itertools.product(stages,effects):
                subset=[x for x in rows if x['source_index']==s['source_index'] and x['region']==q['region'] and x['stage']==stage and x['effect']==effect]
                assert len(subset)==120 and all(x['speaker']==s['speaker'] for x in subset)
                same(rms([x['RMSE_RGB8'] for x in subset]),q[stage+'_'+effect]['pooled_RMSE_RGB8'])
                same(sum(x['MAE_RGB8'] for x in subset)/120,q[stage+'_'+effect]['mean_MAE_RGB8'])
            subset=[x for x in codec if x['source_index']==s['source_index'] and x['region']==q['region']]
            same(rms([x['RMSE_RGB8'] for x in subset]),q['codec_single_image_RMSE_RGB8'])
    for sp in r['speakers']:
        subset=[s for s in r['sources'] if s['speaker']==sp['speaker']];assert len(subset)==sp['clip_count']
        for q in sp['summary']:
            for stage,effect in itertools.product(stages,effects):
                k=stage+'_'+effect
                same(rms([next(v for v in s['summary'] if v['region']==q['region'])[k]['pooled_RMSE_RGB8'] for s in subset]),q[k])
    for a in r['aggregates']:
        for stage,effect in itertools.product(stages,effects):
            k=stage+'_'+effect
            same(rms([next(q for q in s['summary'] if q['region']==a['region'])[k]['pooled_RMSE_RGB8'] for s in r['sources']]),a['clip_equal'][k])
            same(rms([next(q for q in s['summary'] if q['region']==a['region'])[k] for s in r['speakers']]),a['speaker_equal'][k])
    for c in fig['curves']:
        for frame,actual in enumerate(c['curve_RMSE_RGB8'],1):
            subset=[x['RMSE_RGB8'] for x in rows if x['source_index']==c['source_index'] and x['region']==c['region'] and x['stage']==c['stage'] and x['effect']=='expression' and x['frame']==frame]
            assert len(subset)==2;same(rms(subset),actual)
    assert len(fig['curves'])==36
    max_array_RMS_error=0.;pixel_examples=0
    with np.load(OUT/'fixed_window_maps_and_examples_v1.npz',allow_pickle=False) as z:
        for si in range(6):
            ts=sorted([t for t in m['trials'] if t['source_index']==si],key=lambda t:t['anchor'])
            for ai,t in enumerate(ts):
                order=sorted(t['cells'],key=lambda x:x['gesture_seed'])
                a=next(x for x in r['axis_readback'] if x['source_index']==si and x['anchor']==ai+1)
                assert [x['gesture_seed'] for x in order]==[144123,244123]
                assert (a['gesture_144123_side'],a['gesture_244123_side'])==tuple(x['side'] for x in order)
                for gi,cell in enumerate(order):
                    side='left' if cell['side']=='A' else 'right'
                    p=Path(t['render_plan']['path']).parent/'frames'/f'{side}_face_030.png'
                    with Image.open(ROOT/p) as im:raw=np.asarray(im)[80:336,112:368]
                    assert np.array_equal(raw,z[f'source{si}_frame030_raw_four'][ai,gi]);pixel_examples+=1
            for stage,effect in itertools.product(stages,effects):
                array=z[f'source{si}_{stage}_{effect}_near_face_mean_square'];assert np.isfinite(array).all() and (array>=0).all()
                actual=float(np.sqrt(np.mean(array)))
                target=next(q for q in r['sources'][si]['summary'] if q['region']=='near_face_fixed')[stage+'_'+effect]['pooled_RMSE_RGB8']
                max_array_RMS_error=max(max_array_RMS_error,abs(actual-target));same(actual,target,1e-5)
    proc=read(r['process_binding']['path'])
    assert len(proc['processes'])==12 and not proc['stop_reason']
    assert all(p['exited_and_reaped'] and p['returncode']==0 and gone(p) for p in proc['processes'])
    assert proc['peak_RSS_bytes']['combined']<1610612736 and r['CPU_seconds']<480
    save('CPU_numeric_readback_v1.json',dict(status='PASS_REAL_ROWS_REAGGREGATED_AND_ARTIFACT_BINDINGS_UNCHANGED',checked_unique_bindings=len(checked),
        contrast_rows=len(rows),codec_rows=len(codec),all_cartesian_row_keys_unique=True,source_and_speaker_weightings_reproduced=True,
        curves_recomputed=36,fixed_frame30_raw_crops_equal=pixel_examples,max_map_RMS_error_RGB8=max_array_RMS_error,
        canonical_E_G_order_rechecked=True,previous_Wayne22_regression_passed=True,decoder_identities_gone=True,protected_bindings=old['protected_bindings'],
        result_binding=bind(NS+'/result_v1.json'),verifier_publisher_binding=bind('assets/publish_c010_E9_six_source_image_signal_v1.py')))
    save('agent_visual_review_v1.json',dict(status='BOTH_FIXED_FIGURES_VIEWED_BY_AGENT',reviewed_bindings=fig['figure_bindings'],
        observations=['All six source rows are present in both figures, with readable titles and units.',
          'Fixed frame30 raw same-gesture E1/E2 differences and amplified heatmap changes occur around eyes and mouth; pose, hands and occlusion are retained.',
          'MP4 and raw curves diverge; all60 frames shown without deleting low-response intervals. Each panel autoscales its y-axis.',
          'Static figures were inspected. This is not full-motion playback, audio review, human readability acceptance or coordination preference.'],
        illustration_frame_fixed_before_analysis=30,heatmap_range_RGB8=[0,32],human_readability_or_coordination_accepted=False))
    wayne='logs/c010_E9_Wayne22_fixed_gesture_expression_20261021'
    old_media=[bind(wayne+f'/Wayne22_G{g}_E1_vs_E2_view_v1.mp4') for g in (1,2)]
    plan=dict(status='PREPARED_EXISTING_PNG_FIXED_GESTURE_EXPRESSION_EXPORT_NOT_EXECUTED',
        manifest_binding=r['manifest_binding'],signal_result_binding=bind(NS+'/result_v1.json'),
        reference_encoder_binding=bind('assets/encode_c010_E9_Wayne22_fixed_gesture_v1.py'),existing_Wayne22_view_bindings=old_media,
        sources=[dict(source_index=s['source_index'],name=s['name'],speaker=s['speaker']) for s in r['sources']],
        all_six_retained=True,frames=list(range(1,61)),fps=15,duration_seconds=4,
        purpose='Complete native-face E1/E2 comparisons at each identical moving gesture, preserving head pose; use existing PNGs only.',
        layout=dict(width=960,height=560,face_size=[480,480],left='E1 seed144123',right='E2 seed244123',source_order='Canonical G seed from manifest; A/B is not gesture identity'),
        media='Reuse two Wayne22 exports and their readbacks; export ten remaining G-specific views and ten FFV1/bgr0 PCM_s16le masters. MP4 CRF12 is lossy.',
        required_readback=['All600 new master frames bitwise RGB equal to layout; PCM equal to frozen audio crop.',
          'Full decoded MP4 contrast-residual vs matching raw E1/E2 for all60 frames and fixed full/near-face ROIs, without asserting codec-only causality across layouts.',
          'Consolidate all12 views with four-speaker hierarchy and retain weak/occluded frames.',
          'Inspect pre-fixed1/30/60 contact sheets; require no quality pass from static inspection.'],
        source_mutations=False,smoothing=False,amplitude_change=False,speed_change=False,ratings=0,recruitment=False,
        CPU_seconds=480,RSS_limit_bytes=1610612736,FFmpeg_threads=2,STOP_file='STOP.json',
        new_render_calls=0,new_model_calls=0,new_updates=0,GPU_calls=0,human_study_ready=False)
    save('next_CPU_fixed_gesture_expression_export_plan_v1.json',plan)
    source_rows=[]
    for s in r['sources']:
        q=next(q for q in s['summary'] if q['region']=='near_face_fixed')
        e=q['raw_expression']['pooled_RMSE_RGB8'];d=q['decoded_expression']['pooled_RMSE_RGB8'];c=q['codec_contrast_residual_expression']['pooled_RMSE_RGB8'];g=q['raw_gesture']['pooled_RMSE_RGB8']
        source_rows.append(f"| {s['name']} | {('Wayne','Scott','Solomon','Lawrence')[s['speaker']]} | {e:.3f} | {d:.3f} | {c:.3f} | {c/e:.1%} | {g/e:.2f} |")
    agg_rows=[]
    for a in r['aggregates']:
        for weight,title in (('clip_equal','片段等权'),('speaker_equal','说话人等权')):
            q=a[weight];agg_rows.append(f"| {a['region']} | {title} | {q['raw_expression']:.3f} | {q['decoded_expression']:.3f} | {q['codec_contrast_residual_expression']:.3f} |")
    speaker_rows=[]
    for sp in r['speakers']:
        q=next(q for q in sp['summary'] if q['region']=='near_face_fixed')
        speaker_rows.append(f"| {('Wayne','Scott','Solomon','Lawrence')[sp['speaker']]} | {sp['clip_count']} | {q['raw_expression']:.3f} | {q['decoded_expression']:.3f} | {q['codec_contrast_residual_expression']:.3f} |")
    text='''# C-010：六源固定区域表情信号与MP4差分残差

**CPU读回完成：六个固定片段、四位说话人全部保留；在相同动作下更换表情，六源原始PNG均有非零差异，但MP4会改变差分。这里量化的是图像响应与编码污染，尚未证明人类可读性或表情—动作协调收益。**

## 固定比较和完整结果

沿用此前Wayne22的身体480×600、全脸视图480×480、固定近脸256×256矩形（脸图坐标112,80至368,336），每源全部60帧、两个匹配动作种子。每个表情差分是同一动作G下的E2−E1，动作差分是同一表情E下的G2−G1。按真实种子重新排序：G1=144123、G2=244123，奇数源的A/B顺序相反，左右位置不当作动作身份。

编码差分残差定义为`(MP4_E2−MP4_E1)−(PNG_E2−PNG_E1)`。每片段RMS是两个匹配对与60帧全部像素通道的均方根。它不是单幅图像编码误差，也不是先平均图像再求差。

下表均为固定近脸矩形、RGB8数值；G/E为原图动作差分RMS与表情差分RMS之比。

| 片段 | 说话人 | 原图表情RMS | MP4表情RMS | 编码差分残差RMS | 残差/原图表情RMS | 原图G/E |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(source_rows)+'''

六源原图表情RMS为1.69–3.55，编码差分残差为1.45–1.58，其RMS比值为41%–88%。**这个比值不表示损失了41%–88%的表情信息。** MP4表情RMS反而比原图高5.4%–27.6%，同样不代表模型信号或质量提升。Lawrence6与Lawrence108的原图差分较弱，编码残差相对比例较高；保留这两源，不能只展示Wayne22。

原图G/E为11.7–27.8倍，但动作干预同时包含头姿、躯干、手部及遮挡，而且两种干预强度没有校准。这个比值不能证明动作掩盖了表情、不能排名因果影响，也不能当成协调性分数。

## 片段和说话人层级

先在每位说话人内部对片段的平方RMS等权，再开方；说话人等权汇总对四位说话人的平方RMS等权。片段等权汇总对全部六片段的平方RMS等权。所有值仅用于描述，无显著性检验。

| 区域 | 汇总层级 | 原图表情RMS | MP4表情RMS | 编码差分残差RMS |
| --- | --- | ---: | ---: | ---: |
'''+ '\n'.join(agg_rows)+'''

| 说话人 | 片段数 | 近脸原图表情RMS | 近脸MP4表情RMS | 近脸编码差分残差RMS |
| --- | ---: | ---: | ---: | ---: |
'''+ '\n'.join(speaker_rows)+f'''

片段嵌套在四位说话人中，60帧、两种子与12题不是新增独立样本。两种权重下近脸原图RMS分别为2.756与2.841，避免让有两个片段的Scott和Lawrence隐式获得双倍说话人权重。

## 图像检查和证据边界

![全部60帧表情响应与MP4差分残差曲线](../../{NS}/all60_expression_and_codec_curves_v1.png)

![固定第30帧的四组合及表情差分热图](../../{NS}/fixed_frame30_expression_contact_sheet_v1.png)

两图本轮已实际查看，六源与标签完整，曲线未裁掉弱信号区间。第30帧在分析前固定；另外第1/60帧原图保存在NPZ。热图使用统一0–32的平均绝对RGB8映射，属于差异放大显示，不能代表正常播放时的可见程度。曲线各面板纵轴自动缩放，跨源比较应读数值表。

固定示例的眼口附近存在原图差异，头姿和手部遮挡仍保留。矩形包含背景、颈部或手，不是跟踪面部或分割掩码。相同渲染种子也不等于独立噪声对照，低采样、降噪及灰色人物的显示限制仍在。本轮只查看静态图，没有新增完整动态观看、听感或口型同步验收；没有人类可见阈值、评分或偏好证据。

## 执行和复核

CPU执行约{r['CPU_seconds']:.1f}秒，峰值父进程与活动解码器合计{proc['peak_RSS_bytes']['combined']/2**20:.1f}MiB，低于预设1.5GiB；12个FFmpeg解码进程均已回收并按PID与创建时间复核退出。读回2880张原PNG和720个MP4帧，得到12960条差分与4320条单图编码误差；逐行组合键唯一、数值有限、片段/说话人汇总和36条曲线重算通过。第30帧24个近脸裁片与对应原PNG完全一致。

Wayne22全部三个区域的原图、MP4及差分残差、表情与动作RMS均与此前单源结果一致（误差小于1e-7）。源文件、媒体及论文正文/实验正文/原预试协议SHA保持；未调用GPU、模型、渲染器或优化器，没有新增训练、招募与评分。

## 对主线的作用与唯一下一项

这一步确认了“保持动作不变，只换表情”的图像差异存在，并暴露了播放副本对细微差分的污染，防止把显示链路差异误写成C-010配对协调收益。旧E9质量未验收、E580/E583的PILOT_NOT_PROMISING保持，当前不能判方法有效。

下一项是CPU补齐同动作双表情对照：复用六源已有原PNG、统一原生480×480脸图，固定每个G同时展示E1/E2；复用Wayne22两份既有输出，补其余五源的十份FFV1/PCM母版与MP4副本，保留原速、全部帧及弱信号片段，并逐帧核验母版与MP4差分残差。此处只固定计划，尚未编码其余五源；不新增渲染或模型调用，不开展评分，不宣称已可用于盲评。

- [完整六源数值结果](../../{NS}/result_v1.json)
- [真实数据重聚合与SHA复核](../../{NS}/CPU_numeric_readback_v1.json)
- [本轮静态图检查记录](../../{NS}/agent_visual_review_v1.json)
- [下一项CPU固定同动作表情对照计划](../../{NS}/next_CPU_fixed_gesture_expression_export_plan_v1.json)
- [原六源配对视频总入口](2026-10-21-c010-E9-six-source-material-index.md)
'''
    old_task='- 当前唯一下一项为CPU六源固定区域表情信号及MP4编码残差复核：沿用已固定身体/脸部/近脸区域和全部60帧，比较同动作表情差异及同表情动作差异，按片段/说话人汇总并保留头姿/遮挡混淆；不新增渲染、模型生成、GPU、训练、招募或评分，不以像素数值判人类可读性。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old_task)==1
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010六源固定区域CPU复核完成**：全部60帧/6片段/4说话人保留；近脸原图表情RMS1.69–3.55、编码差分残差1.45–1.58，MP4差异增大不能判质量改善。尚无可读性或协调收益结论；下一为现有PNG同动作双表情对照补齐。见[完整结果]({link})。'
    new_task='- [x] `P1` 六源固定区域表情信号与MP4差分残差CPU复核：2880原图/720解码帧、全60帧、6片段/4说话人分层，真实逐行重聚合与静态图检查通过，12解码进程退出；不判人类可读性或协调收益。[结果](records/2026-10-21-c010-E9-six-source-image-signal.md)。\n- 当前唯一下一项为CPU补齐六源同动作双表情对照：复用Wayne22两份既有输出，以其余五源现有PNG制作十份原生脸部E1/E2的FFV1/PCM母版及MP4副本，保留各G的共同头姿、全部60帧/原速及弱信号，逐帧核验RGB/PCM和MP4差分残差；不新增渲染、模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;data=p.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old_task.encode(),new_task.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(data)
    for b in old['protected_bindings']:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='SIX_SOURCE_FIXED_ROI_CPU_SIGNAL_AUDIT_COMPLETE',record_binding=bind(RECORD),
        result_binding=bind(NS+'/result_v1.json'),numeric_binding=bind(NS+'/CPU_numeric_readback_v1.json'),visual_binding=bind(NS+'/agent_visual_review_v1.json'),
        next_plan_binding=bind(NS+'/next_CPU_fixed_gesture_expression_export_plan_v1.json'),figure_bindings=fig['figure_bindings'],protected_bindings=old['protected_bindings'],
        sources=6,speakers=4,all_frames=60,raw_PNGs=2880,MP4_frames=720,source_SHA_unchanged=True,owned_processes_gone=True,
        new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0,human_readability_or_coordination_accepted=False,next_task=plan['purpose']))
    print(json.dumps(dict(status='PUBLISHED_SIX_SOURCE_CPU_SIGNAL_AUDIT',checked_unique_bindings=len(checked),map_RMS_error=max_array_RMS_error,available_RAM_GiB=round(psutil.virtual_memory().available/2**30,2))))

if __name__=='__main__':main()
