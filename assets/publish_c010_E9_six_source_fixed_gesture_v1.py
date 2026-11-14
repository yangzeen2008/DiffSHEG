# -*- coding: utf-8 -*-
"""Deliver six-source fixed-gesture expression media, with real-data readback."""
from pathlib import Path
import hashlib,itertools,json,math,random
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_fixed_gesture_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-six-source-fixed-gesture.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def rms(v):return math.sqrt(sum(x*x for x in v)/len(v))
def gone(p):
    if p['birth'] is None:return p['exited_and_reaped']
    try:return psutil.Process(p['pid']).create_time()!=p['birth']
    except psutil.NoSuchProcess:return True

def main():
    r=read(NS+'/result_v1.json');p=read(NS+'/execution_plan_v1.json');proc=read(NS+'/process_exit_v1.json')
    visual=read(NS+'/agent_visual_review_v1.json')
    assert visual['both_all6_fixed_1_30_60_sheets_inspected'] and not visual['human_readability_or_coordination_accepted']
    assert r['all720_master_frames_RGB_equal'] and r['all1440_native_face_windows_equal'] and r['all12_master_PCM_equal']
    assert r['all6_within_source_AAC_tracks_equal'] and (r['new_master_files'],r['new_MP4_files'],r['reused_master_files'],r['reused_MP4_files'])==(10,10,2,2)
    assert len(r['results'])==12 and len(r['lossless_frame_checks'])==720 and len(r['probes'])==24
    expected=set(itertools.product(range(6),(1,2),range(1,61)))
    assert {(x['source_index'],x['gesture_index'],x['frame']) for x in r['lossless_frame_checks']}==expected
    rows=r['per_frame_rows'];assert len(rows)==2880
    assert {(x['source_index'],x['gesture_index'],x['frame'],x['kind'],x['region']) for x in rows}==set(itertools.product(range(6),(1,2),range(1,61),('master','view'),('face_view_full','near_face_fixed')))
    keys=('raw_expression_RMSE_RGB8','decoded_expression_RMSE_RGB8','contrast_residual_RMSE_RGB8','single_image_codec_RMSE_RGB8')
    for x in rows:assert all(math.isfinite(x[k]) and x[k]>=0 for k in keys)
    for s in r['sources']:
        for q in s['summary']:
            for kind in ('master','view'):
                rr=[x for x in rows if x['source_index']==s['source_index'] and x['region']==q['region'] and x['kind']==kind]
                assert len(rr)==120
                for k in keys:assert abs(rms([x[k] for x in rr])-q[kind][k])<1e-10
            assert q['master']['contrast_residual_RMSE_RGB8']==q['master']['single_image_codec_RMSE_RGB8']==0
    baseline=read(read(p['scope_binding']['path'])['signal_result_binding']['path'])
    for s in r['sources']:
        for q in s['summary']:
            old=next(x for x in baseline['sources'][s['source_index']]['summary'] if x['region']==q['region'])
            assert abs(q['master']['raw_expression_RMSE_RGB8']-old['raw_expression']['pooled_RMSE_RGB8'])<2e-5
    old_wayne=read('logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/verification_receipt_v1.json')
    for q in r['sources'][0]['summary']:
        old=next(x for x in old_wayne['summary'] if x['region']==q['region'])
        for kind in ('master','view'):
            for k in keys:assert abs(q[kind][k]-old[kind][k])<1e-10
    checked={}
    bs=p['input_bindings']+[r['execution_plan_binding'],r['scope_binding'],r['reference_script_binding']]+r['review_sheet_bindings']+r['decoded_still_bindings']
    bs += [b for x in r['results'] for b in x['media'].values()]+visual['reviewed_bindings']
    for b in bs:assert bind(b['path'])==b,b['path'];checked[b['path']]=b
    assert len(proc['processes'])==92 and all(x['returncode']==0 and x['exited_and_reaped'] and gone(x) for x in proc['processes'])
    assert not proc['stop_reason'] and proc['seconds']<480 and proc['peak_RSS_bytes']['combined']<1610612736
    aggregates=[];speakers=[]
    for speaker in range(4):
        subset=[s for s in r['sources'] if s['speaker']==speaker];summary=[]
        for region in ('face_view_full','near_face_fixed'):
            q=dict(region=region)
            for kind in ('master','view'):
                q[kind]={k:rms([next(x for x in s['summary'] if x['region']==region)[kind][k] for s in subset]) for k in keys}
            summary.append(q)
        speakers.append(dict(speaker=speaker,clip_count=len(subset),summary=summary))
    for region in ('face_view_full','near_face_fixed'):
        a=dict(region=region)
        for weighting,subset in (('clip_equal',r['sources']),('speaker_equal',speakers)):
            a[weighting]={kind:{k:rms([next(x for x in s['summary'] if x['region']==region)[kind][k] for s in subset]) for k in keys} for kind in ('master','view')}
        aggregates.append(a)
    save('CPU_delivery_readback_v1.json',dict(status='PASS_FULL_MEDIA_REAL_ROWS_AND_ARTIFACT_BINDINGS',checked_unique_bindings=len(checked),
        actual_row_count=len(rows),all_cartesian_keys_unique=True,all_source_RMS_reproduced=True,previous_Wayne22_full_metric_regression=True,
        speakers=speakers,aggregates=aggregates,all92_owned_processes_gone=True,result_binding=bind(NS+'/result_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_six_source_fixed_gesture_v1.py')))
    # Prepare an internal plan only. No neutral media, interface or human response is made here.
    trials=[]
    for pair in r['results']:
        si=pair['source_index'];gi=pair['gesture_index'];e=1 if (si+gi)%2==0 else 2
        for condition,es in (('different',[e,3-e]),('same',[e,e])):
            opaque=hashlib.sha256(f'c010-readable-v1/{si}/{gi}/{condition}'.encode()).hexdigest()[:16]
            trials.append(dict(trial_id=opaque,source_index=si,speaker=pair['speaker'],gesture_index=gi,
                expression_indices_left_right=es,private_answer=condition,face_PNG_mapping='execution_plan pairs streams indexed by expression',
                native_face=[480,480],frames=60,fps=15,duration_seconds=4))
    random.Random(20261021).shuffle(trials)
    assert len(trials)==24 and sum(x['private_answer']=='same' for x in trials)==12
    assert sum(x['private_answer']=='different' and x['expression_indices_left_right'][0]==1 for x in trials)==6
    next_plan=dict(status='INTERNAL_CPU_READABILITY_PACKAGE_PLAN_NOT_EXECUTED',purpose='Check whether existing E1/E2 expression interventions can be distinguished under identical moving gesture before coordination testing.',
        execution_plan_binding=bind(NS+'/execution_plan_v1.json'),media_result_binding=bind(NS+'/result_v1.json'),private_trials=trials,shuffle_seed=20261021,
        scope='CPU existing-PNG media and offline task package only; no server, recruitment, invitations, submitted responses or automatic human study.',
        design=dict(sources=6,speakers=4,gestures_per_source=2,different_trials=12,same_control_trials=12,
          same_control_E1=6,same_control_E2=6,different_E1_left=6,different_E2_left=6,
          same_G_on_both_sides=True,all_frames_retained=True,conditions_hidden=True),
        public_materials='Neutral A/B labels and opaque IDs only; no source names, seed, E/G, original/swapped or answers. Keep private mapping outside public media directory.',
        outputs='24 FFV1/bgr0 PCM masters and 24 MP4 CRF12 copies from existing PNGs plus an offline task interface, empty response schema and fixed scoring description.',
        question='Are the two facial-expression sequences the same or different? Same / Different / Unable to tell; optional confidence and display issues.',
        scoring='No scores without genuine human responses. Report same specificity and different sensitivity, unable counts and coverage by clip then speaker; primary rates include unable as non-correct, secondary answered-only rates are clearly labelled. Repeated gestures and raters are not independent source clips.',
        human_acceptance_threshold=None,coordination_conclusion=False,
        required_checks=['Same controls raw face PNGs identical; master RGB/PCM exact for all frames.',
          'Measure MP4 left-right contrast in same controls as well as different trials, retaining compression-related false differences.',
          'Verify side and condition balance plus source/speaker grouping, no answer labels in public artifact, no fictitious responses.',
          'All original candidate quality limitations and old 48-trial protocol remain unchanged.'],
        CPU_seconds=480,RSS_limit_bytes=1610612736,FFmpeg_threads=2,STOP_file='STOP.json',
        render_calls=0,model_calls=0,GPU_calls=0,updates=0,ratings=0,human_study_ready=False)
    save('next_CPU_neutral_readability_package_plan_v1.json',next_plan)
    media_rows=[];metric_rows=[]
    for source in r['sources']:
        ps=[x for x in r['results'] if x['source_index']==source['source_index']]
        links=' / '.join(f"[G{x['gesture_index']}原速MP4](../../{x['media']['view']['path']})" for x in ps)
        masters=' / '.join(f"[G{x['gesture_index']}母版](../../{x['media']['master']['path']})" for x in ps)
        media_rows.append(f"| {source['name']} | {('Wayne','Scott','Solomon','Lawrence')[source['speaker']]} | {links} | {masters} |")
        q=next(x for x in source['summary'] if x['region']=='near_face_fixed');v=q['view'];old=q['previous_layout_CRF18_residual_RMSE_RGB8'];res=v['contrast_residual_RMSE_RGB8']
        metric_rows.append(f"| {source['name']} | {q['master']['raw_expression_RMSE_RGB8']:.3f} | {v['decoded_expression_RMSE_RGB8']:.3f} | {res:.3f} | {old:.3f} | {1-res/old:.1%} |")
    speaker_rows=[]
    for sp in speakers:
        q=next(x for x in sp['summary'] if x['region']=='near_face_fixed')
        speaker_rows.append(f"| {('Wayne','Scott','Solomon','Lawrence')[sp['speaker']]} | {sp['clip_count']} | {q['master']['raw_expression_RMSE_RGB8']:.3f} | {q['view']['contrast_residual_RMSE_RGB8']:.3f} |")
    text='''# C-010：六源同动作双表情原速对照

**六源12组同动作双表情对照已齐备：复用Wayne22两组，补其余五源十组。12份无损母版720个整帧RGB、1440个原生脸部窗口及原PCM音频全部重新解码核验一致；没有新增渲染或模型调用。**

每组左右共用一段随时间变化的动作和头姿，左E1、右E2，只换表情；不是把人物动作冻结。每份保持原生480×480脸部视图、15fps、60帧、原速4秒和相同音频。脸部视图仍包含肩、手和背景，既有抖动、遮挡、少动、表情限幅与灰色人物限制均保留。

## 12组对照入口

| 片段 | 说话人 | 同动作双表情播放副本 | FFV1/PCM无损母版 |
| --- | --- | --- | --- |
'''+ '\n'.join(media_rows)+f'''

G1/G2依据真实种子144123/244123，不依据原视频左右位置。奇数源的原A/B顺序相反，跨锚点取同一动作种子。原六源配对视频仍在[原配／交换材料总入口](2026-10-21-c010-E9-six-source-material-index.md)；本页隔离表情差异，用途不同。

## 数值检查

下表为固定近脸256×256矩形，在两个G及全部60帧上汇总的RGB8均方根。母版表情差分残差与单图编码误差全六源均为0，原图表情差分与此前六源审计一致。

| 片段 | 原图表情RMS | 新MP4表情RMS | 新MP4差分残差RMS | 旧拼版CRF18残差RMS | 数值残差降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(metric_rows)+'''

六源新播放副本的近脸差分残差约1.09–1.18，旧拼版为1.45–1.58，数值下降约25%–26%。**布局和CRF同时改变，不能把全部降幅归因于CRF；这也不是模型质量提升或人类可见性证明。** 播放副本仍是H.264/yuv420p与AAC有损编码，不能按无损母版使用。编码残差与原图表情RMS比值不表示丢失信息的比例。

| 说话人 | 片段数 | 近脸原图表情RMS | 新MP4近脸差分残差RMS |
| --- | ---: | ---: | ---: |
'''+ '\n'.join(speaker_rows)+f'''

同说话人的片段先按平方RMS等权后开方，再做四位说话人等权汇总。详细片段等权与说话人等权值保存在CPU读回凭证；无显著性检验，不能将60帧、两种子或多个观看者当成新增独立源。

## 静态检查范围

![G1六源固定第1/30/60帧](../../{NS}/all6_G1_fixed_frames_1_30_60_v1.png)

![G2六源固定第1/30/60帧](../../{NS}/all6_G2_fixed_frames_1_30_60_v1.png)

两张表本轮已实际查看：六源行、G1/G2和第1/30/60帧齐备；同一时刻两侧头姿、手部位置对应，眼口形态有局部差别，遮挡与弱变化保留。表中缩略图只用于静态接线检查，媒体里的脸图未缩放；另存了12张960×560解码第30帧。这里没有完整动态观看、听感、口型同步或人类可读性验收，也没有协调偏好评分。

## 执行和证据

本轮新增10份FFV1/bgr0+PCM_s16le母版与10份CRF12/AAC MP4，复用Wayne22已有两份母版和两份副本，并对全部12组重新做完整解码。母版720整帧SHA与拼版输入一致，另外逐帧从当前PNG重拼再次比较，1440个原生窗口完全相同。全部12份母版音轨与原64000点16kHz单声道PCM逐字节相同；每源两G的AAC解码彼此一致，但含尾填充64512点，不称与原PCM相同。24份媒体均60帧、15fps、4秒，声画起点为0。

总执行{proc['seconds']:.2f}秒，父进程与活动子进程峰值合计{proc['peak_RSS_bytes']['combined']/2**20:.1f}MiB；92个探测、编码及解码子进程均退出回收，原图、原媒体和受保护文件SHA复核保持。2880条逐帧数值组合键唯一，片段RMS重新聚合、Wayne22旧同动作结果全部指标回归均通过。

论文正文、实验正文、原48题预试协议以及旧E9未验收状态保持；E580/E583仍为PILOT_NOT_PROMISING。当前只确认对照材料与显示读回完整，没有训练改进或C-010协调收益结论。

## 唯一下一项

CPU准备24题中性可读性预试包：覆盖全部六源与两G，每对一题真实E1/E2差异、一题相同表情控制，去掉源名、种子、E/G与原配标签，只保留A/B及不透露条件的题号。不同表情左右位置与相同控制的E1/E2各半，固定乱序；计分先按片段再按说话人，单独报告相同题识别率、不同题识别率与无法判断，不能只报容易得到的总体比例。

本轮仅固定内部计划，尚未生成中性媒体或界面，也没有启动招募、邀请、提交或评分。不替代原48题协调协议，不把“表情有差别”当作“配对更协调”；不设未经依据的人类可见性通过阈值。

- [完整媒体与全帧数值读回](../../{NS}/result_v1.json)
- [真实数据重聚合、片段/说话人汇总与SHA复核](../../{NS}/CPU_delivery_readback_v1.json)
- [静态图检查凭证](../../{NS}/agent_visual_review_v1.json)
- [CPU执行参数与所有输入](../../{NS}/execution_plan_v1.json)
- [进程退出与资源峰值](../../{NS}/process_exit_v1.json)
- [下一项内部CPU准备计划，尚未执行](../../{NS}/next_CPU_neutral_readability_package_plan_v1.json)
'''
    old_task='- 当前唯一下一项为CPU补齐六源同动作双表情对照：复用Wayne22两份既有输出，以其余五源现有PNG制作十份原生脸部E1/E2的FFV1/PCM母版及MP4副本，保留各G的共同头姿、全部60帧/原速及弱信号，逐帧核验RGB/PCM和MP4差分残差；不新增渲染、模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old_task)==1
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010六源同动作双表情对照齐备**：12组原速对照、12份无损母版全部RGB/PCM读回通过，补10组并复用首源2组；近脸MP4差分残差约1.09–1.18，无人类可读性或协调收益判定。下一CPU中性可读性预试包准备，尚不招募或评分。见[全部对照]({link})。'
    new_task='- [x] `P1` 六源同动作双表情对照齐备：补10组并复用首源2组，全部12母版720整帧RGB/1440原生窗口/PCM、MP4差分读回，92子进程回收；静态检查通过，无可读性或协调收益结论。[视频与证据](records/2026-10-21-c010-E9-six-source-fixed-gesture.md)。\n- 当前唯一下一项为CPU准备24题中性可读性预试包：全部六源两G、12不同表情题及12相同表情控制，去掉源名/种子/E/G标签并固定左右平衡与乱序，核验逐帧RGB/PCM及相同控制编码差分，提供离线界面/空答卷格式/片段及说话人计分规则；不新增渲染、模型、GPU、训练，不招募/邀请/收集或虚构评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;data=path.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old_task.encode(),new_task.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(data)
    prior=read('logs/c010_E9_six_source_image_signal_20261021/current_handoff_and_result_v1.json')
    for b in prior['protected_bindings']:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='SIX_SOURCE_ALL12_FIXED_GESTURE_EXPRESSION_MEDIA_COMPLETE',record_binding=bind(RECORD),
        result_binding=bind(NS+'/result_v1.json'),numeric_binding=bind(NS+'/CPU_delivery_readback_v1.json'),visual_binding=bind(NS+'/agent_visual_review_v1.json'),
        process_binding=bind(NS+'/process_exit_v1.json'),next_plan_binding=bind(NS+'/next_CPU_neutral_readability_package_plan_v1.json'),
        protected_bindings=prior['protected_bindings'],source_clips=6,speakers=4,views=12,masters=12,master_frames=720,
        owned_processes_gone=True,new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0,human_study_ready=False,
        human_readability_or_coordination_accepted=False,next_task=next_plan['purpose']))
    print(json.dumps(dict(status='PUBLISHED_ALL12_FIXED_GESTURE_EXPRESSION_MEDIA',checked_unique_bindings=len(checked),aggregates=aggregates)))

if __name__=='__main__':main()
