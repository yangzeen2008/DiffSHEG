# -*- coding: utf-8 -*-
"""Publish preparation with explicit browser-runtime and human-evidence gaps."""
from pathlib import Path
import hashlib,itertools,json,math,re,zipfile
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_neutral_readability_package_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-neutral-readability-package.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def gone(p):
    if p['birth'] is None:return p['exited_and_reaped']
    try:return psutil.Process(p['pid']).create_time()!=p['birth']
    except psutil.NoSuchProcess:return True
def rms(xs):return math.sqrt(sum(x*x for x in xs)/len(xs))
def main():
    r=read(NS+'/media_result_v1.json');p=read(NS+'/execution_plan_v1.json');ui=read(NS+'/interface_preparation_v1.json');pr=read(NS+'/process_exit_v1.json')
    visual=read(NS+'/agent_visual_review_v1.json');static=read(NS+'/static_interface_check_v1.json');blocked=read(NS+'/browser_runtime_block_v1.json')
    assert visual['all24_frame1_30_60_sheets_inspected'] and static['returncode']==0
    assert blocked['status']=='BROWSER_FILE_PROTOCOL_REJECTED_BY_SECURITY_POLICY' and not blocked['workaround_attempted']
    assert not static['browser_runtime_tested'] and not blocked['browser_runtime_tested']
    assert r['all_master_RGB_PCM_exact'] and r['same_control_raw_difference_zero'] and r['all6_within_source_AAC_tracks_equal']
    assert r['master_frames']==1440 and r['native_face_windows']==2880 and len(r['probes'])==48
    trials=r['results'];ids={t['trial_id'] for t in trials};assert len(ids)==len(trials)==24
    assert len(r['lossless_frame_checks'])==1440 and {(x['trial_id'],x['frame']) for x in r['lossless_frame_checks']}==set(itertools.product(ids,range(1,61)))
    rows=r['per_frame_rows'];assert len(rows)==5760
    assert {(x['trial_id'],x['kind'],x['frame'],x['region']) for x in rows}==set(itertools.product(ids,('master','view'),range(1,61),('face_view_full','near_face_fixed')))
    lookup={t['trial_id']:t for t in trials}
    keys=('raw_difference_RMS','decoded_difference_RMS','contrast_residual_RMS','single_image_codec_RMS')
    for x in rows:
        assert all(math.isfinite(x[k]) and x[k]>=0 for k in keys)
        assert x['condition']==lookup[x['trial_id']]['private_answer'] and x['source_index']==lookup[x['trial_id']]['source_index']
        if x['kind']=='master':assert x['contrast_residual_RMS']==x['single_image_codec_RMS']==0
        if x['condition']=='same':assert x['raw_difference_RMS']==0
    for q in r['summary']:
        rr=[x for x in rows if x['kind']=='view' and x['source_index']==q['source_index'] and x['condition']==q['condition'] and x['region']==q['region']]
        assert len(rr)==120
        for k in keys:assert abs(rms([x[k] for x in rr])-q[k])<1e-10
    scope=read(r['scope_binding']['path']);assert [x['trial_id'] for x in trials]==[x['trial_id'] for x in scope['private_trials']]
    for t in trials:
        assert t['expression_indices_left_right']==next(q for q in scope['private_trials'] if q['trial_id']==t['trial_id'])['expression_indices_left_right']
        assert (t['expression_indices_left_right'][0]==t['expression_indices_left_right'][1])==(t['private_answer']=='same')
    for si in range(6):
        for gi in (1,2):
            group=[x for x in trials if x['source_index']==si and x['gesture_index']==gi];assert len(group)==2 and {x['private_answer'] for x in group}=={'same','different'}
    assert sum(x['private_answer']=='same' and x['expression_indices_left_right'][0]==1 for x in trials)==6
    assert sum(x['private_answer']=='different' and x['expression_indices_left_right'][0]==1 for x in trials)==6
    checked={};bindings=p['input_bindings']+ui['input_bindings']+ui['public_file_bindings']+[ui['public_only_archive_binding'],ui['empty_response_score_binding']]
    bindings+=r['review_sheet_bindings']+r['decoded_still_bindings']+[b for t in trials for b in t['media'].values()]
    for b in bindings:assert bind(b['path'])==b,b['path'];checked[b['path']]=b
    public=read(NS+'/public/trials.json');assert [t['trial_id'] for t in public['trials']]==[t['trial_id'] for t in trials]
    expected={'index.html','trials.json','empty-responses.json','response-schema.json'}|{x['video'] for x in public['trials']}
    assert {f.relative_to(OUT/'public').as_posix() for f in (OUT/'public').rglob('*') if f.is_file()}==expected
    with zipfile.ZipFile(OUT/'public_package_v1.zip') as z:
        assert set(z.namelist())==expected and z.testzip() is None
        for name in z.namelist():assert z.read(name)==(OUT/'public'/name).read_bytes()
    html=(OUT/'public/index.html').read_text('utf8')
    assert not re.search(r'private_answer|source_index|speaker|gesture_index|expression_indices|seed|Wayne|Scott|Solomon|Lawrence|144123|244123|原配|交换',html)
    assert 'connect-src \'none\'' in html and 'fetch(' not in html and 'localStorage' not in html
    empty=read(NS+'/public/empty-responses.json');assert empty['responses']==[]
    empty_scored=read(NS+'/empty_response_score_readback_v1.json');assert empty_scored['scores'] is None and empty_scored['human_responses']==0
    assert len(pr['processes'])==192 and all(x['returncode']==0 and x['exited_and_reaped'] and gone(x) for x in pr['processes'])
    assert not pr['stop_reason'] and pr['seconds']<480 and pr['peak_RSS_bytes']['combined']<1610612736
    prior=read('logs/c010_E9_six_source_fixed_gesture_20261021/current_handoff_and_result_v1.json')
    for b in prior['protected_bindings']:assert bind(b['path'])==b
    table=[];speakers=[]
    for si in range(6):
        same=next(q for q in r['summary'] if q['source_index']==si and q['condition']=='same' and q['region']=='near_face_fixed')
        diff=next(q for q in r['summary'] if q['source_index']==si and q['condition']=='different' and q['region']=='near_face_fixed')
        name=('Wayne22','Scott101','Solomon57','Lawrence6','Scott26','Lawrence108')[si]
        table.append(f"| {name} | {same['raw_difference_RMS']:.3f} | {same['decoded_difference_RMS']:.3f} | {diff['raw_difference_RMS']:.3f} | {diff['decoded_difference_RMS']:.3f} |")
    for sp in range(4):
        ss=sorted({x['source_index'] for x in trials if x['speaker']==sp});d=dict(speaker=sp,clip_count=len(ss),conditions={})
        for condition in ('same','different'):
            rr=[q for q in r['summary'] if q['source_index'] in ss and q['condition']==condition and q['region']=='near_face_fixed']
            d['conditions'][condition]={k:rms([q[k] for q in rr]) for k in keys}
        speakers.append(d)
    save('CPU_package_readback_v1.json',dict(status='PASS_NEUTRAL_MEDIA_PUBLIC_ARCHIVE_AND_EMPTY_SCORE_READBACK',checked_unique_bindings=len(checked),
        sources=6,speakers=4,conditions_balanced=True,same_control_E1_E2_counts=[6,6],different_left_E1_E2_counts=[6,6],all_row_keys_unique=True,
        per_source_RMS_reproduced=True,speaker_summaries=speakers,public_archive_exact28_entries=True,private_answer_material_excluded=True,
        master_frames=1440,native_face_windows=2880,owned192_processes_gone=True,protected_bindings=prior['protected_bindings'],
        public_archive_binding=ui['public_only_archive_binding'],browser_runtime_tested=False,human_responses=0,scores=None,
        publisher_binding=bind('assets/publish_c010_E9_neutral_readability_package_v1.py')))
    next_gate=dict(status='WAITING_FOR_LOCAL_OFFLINE_PLAYBACK_ACCEPTANCE_AND_GENUINE_OBSERVATIONS',
        public_archive_binding=ui['public_only_archive_binding'],public_index_binding=bind(NS+'/public/index.html'),
        reason='Browser tool security policy rejects local file pages. No server or alternative browser workaround was used. Static syntax and media decode do not certify browser playback or download.',
        local_acceptance=['Unzip the public-only package and open index.html in the user desktop browser.',
          'Verify original-speed video/audio playback, completion gating, replay and initial unanswered state.',
          'Download with no choices and confirm responses remains empty; this is a technical check, not an observer score.'],
        observation_boundary='Only a genuinely supplied response file may be scored. Do not fill answers from the private mapping or auto-start recruitment.',
        scoring_script_binding=bind('assets/score_c010_E9_readability_v1.py'),empty_response_template_binding=bind(NS+'/public/empty-responses.json'),
        heartbeat_behavior='Recheck only for newly supplied acceptance evidence or genuine response files. If absent, preserve this pending gate; do not regenerate media, retry a blocked browser path, start GPU, training, recruitment or invent scores.',
        GPU_required=False,human_responses=0,human_study_ready=False)
    save('next_local_acceptance_and_observation_gate_v1.json',next_gate)
    text=f'''# C-010：24题中性可读性预试准备包

**材料已生成并完成CPU核验；尚未通过浏览器运行验收，也没有真实人类答卷。不能把本页当成可读性或协调性实验结果。**

- [仅含中性页面与24个MP4的离线ZIP](../../{NS}/public_package_v1.zip)
- [离线页面源文件](../../{NS}/public/index.html)
- [空答卷模板](../../{NS}/public/empty-responses.json)
- [答卷格式](../../{NS}/public/response-schema.json)

只分发ZIP中的28个文件：解压后打开`index.html`，保留同目录的`media`。私有答案映射、母版与诊断凭证均在public目录外，未进入ZIP。页面代码内嵌固定题单，不依赖网络或服务器，没有自动提交。页面设计为完整原速播放后才开放选项、允许重播、下载当前实际选择；未填写题目不自动产生答案。上述交互仅完成源码和语法检查，实际浏览器行为仍待验收。

## 固定设计

六源、四位说话人、每源两个动作G；每个G一题不同表情、一题相同表情控制，共12不同题与12相同题。同一题左右动作及头姿共用，保留全部60帧/15fps/4秒、原生480×480脸部图、原音频，不平滑、改速或改变幅度。不同题E1在左/E2在左各6，相同题E1/E1及E2/E2各6；题序按预先固定的随机种子保持。公开画面只有A/B，不显示源名、种子、E/G、原配/交换或答案。

相同题直接使用同一表情的同帧PNG放到左右，源像素逐帧完全相同。不同题使用已有E1/E2。同一人物、音频和动作会重复，观察者可能认出片段；“无条件标签”不等于保证完整盲法。灰色人物、低采样渲染、少动、残余抖动、脸图里的肩手/背景和遮挡均保留，不把不利样本删掉。

## 新的实际观察：相同题仍有MP4伪差

下表为固定近脸256×256、两G与全部60帧的RGB8差分RMS，仅描述图像。母版编码残差与单图编码误差全题均为0。

| 片段 | 相同题原图差分 | 相同题MP4差分 | 不同题原图差分 | 不同题MP4差分 |
| --- | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

相同题原图差分全为0，但MP4仍出现约1.00–1.07的近脸差分。说明即使没有真实表情干预，编码也能产生左右像素差别；后续必须保留相同题误判这一对照，不能用“检测到非零像素差”代替辨认出了表情。数值没有人类可见阈值，不能据此说人一定会误判。

不同题原图RMS与此前六源分析保持一致；公开标签和部分左右顺序改变后，MP4结果是本轮新解码值，没有套用旧拼版数据。按片段和说话人层级的完整汇总保存在读回JSON中，24题、两G、60帧或多个观看者不算新增独立片段/说话人。

## 媒体、空答卷和静态检查

24份FFV1/bgr0+PCM_s16le母版1440整帧RGB、2880个原生脸部窗口逐像素一致，音轨均与原64000点PCM逐字节相同；24份H.264/yuv420p CRF12/AAC播放副本完整解码。48媒体均60帧、15fps、4秒、声画0起点。每源四题AAC解码彼此一致，尾填充64512点，不称与原PCM无损相同。

5760条逐帧统计的组合键唯一、数值有限、片段RMS独立重聚合一致；相同题原图差分逐行0。原输入、源媒体及受保护文件SHA保持。媒体执行{pr['seconds']:.2f}秒，父进程与活动子进程峰值{pr['peak_RSS_bytes']['combined']/2**20:.1f}MiB；192个编码/探测/解码进程已全部回收。未启用GPU、模型、渲染器或训练。

三张全24题第1/30/60帧静态表已查看，标签只含A/B，头姿/手部对应，弱变化与遮挡保留；缩略图检查不等于动态人类可读性检查。JavaScript通过`node --check`语法检查，仅解析源码，没有执行浏览器或模拟DOM。ZIP目录及全部字节读回一致，不包含答案映射。

空答卷的`responses`确实为`[]`；实际调用计分工具返回`NO_HUMAN_RESPONSES`、`scores:null`。没有生成虚构人类选择，也没有用私有答案自动填写界面。

## 计分规则与证据边界

题目只问表情变化相同/不同/无法判断，另可填写把握程度和显示问题。完整真实答卷到达后，分别按片段计算相同题识别率与不同题识别率，无法判断在主分析中记为非正确；同时单独报告无法判断数量、答题覆盖率与明确标为次要的排除无法判断比例。缺题时不计算主识别率，防止只答容易题导致虚高。说话人内部先对片段等权，再对四位说话人等权；不把24次回答作为独立源，不做当前样本的显著性或协调收益判断，也未设置未经依据的通过阈值。

研究侧计分命令为：

```powershell
.venv/Scripts/python.exe -B -X utf8 assets/score_c010_E9_readability_v1.py <真实答卷.json>
```

页面与计分器尚未用真实非空人类答卷验证。当前相同/不同控制也不替代原48题协调偏好协议；旧E9未验收、E580/E583的PILOT_NOT_PROMISING保持，论文正文/实验正文/原协议SHA未改。

## 当前明确卡点

自动浏览器安全策略只允许http/https，拒绝本地`file:`页面。本轮没有改用服务器、其他浏览器通道或其他绕过方式，因此**视频在页面中的播放、完成门槛、重播与答卷下载尚未实际验收**。这是运行验收缺口，不是GPU或模型资源不足。

下一步是用户本机离线打开页面的技术验收，随后才是使用真实观察判断表情是否可辨。可先完全不选答案，检查播放与空答卷下载。材料准备结束后，自动续跑只检查是否出现新的验收凭证/真实答卷；没有新输入时保持待验收，不重复编码、不新开GPU、不替代人填写评分或自动招募。

- [本轮完整私有媒体读回，勿随公开包分发](../../{NS}/media_result_v1.json)
- [公开包、逐行数据与SHA复核](../../{NS}/CPU_package_readback_v1.json)
- [静态图检查](../../{NS}/agent_visual_review_v1.json)
- [浏览器策略阻止的具体边界](../../{NS}/browser_runtime_block_v1.json)
- [下一步本机验收与真实观察关口](../../{NS}/next_local_acceptance_and_observation_gate_v1.json)
'''
    old_task='- 当前唯一下一项为CPU准备24题中性可读性预试包：全部六源两G、12不同表情题及12相同表情控制，去掉源名/种子/E/G标签并固定左右平衡与乱序，核验逐帧RGB/PCM及相同控制编码差分，提供离线界面/空答卷格式/片段及说话人计分规则；不新增渲染、模型、GPU、训练，不招募/邀请/收集或虚构评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old_task)==1
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010中性可读性材料已准备**：24题/12相同控制、1440无损整帧RGB/PCM及公开ZIP核验通过；空答卷无评分。相同题MP4仍有约1.00–1.07近脸伪差，不能当成表情信号。浏览器file策略阻止运行实测，下一为本机离线播放/空答卷下载验收及真实观察，非GPU卡点。见[材料与限制]({link})。'
    new_task='- [x] `P1` 24题中性可读性材料CPU准备：12不同/12相同、左右平衡/固定乱序、1440整帧RGB/PCM、公开ZIP排除答案映射、空答卷不计分、静态检查完成；浏览器运行仍待验收，无真实评分。[材料与限制](records/2026-10-21-c010-E9-neutral-readability-package.md)。\n- 当前唯一下一项为本机离线播放与空答卷下载实际验收，随后才接收真实可读性观察；自动浏览器file协议被安全策略拒绝，当前不具备浏览器运行通过凭证。没有新的验收凭证/真实答卷时只保留待验收状态，不重复编码、不绕过浏览器限制、不新开GPU/训练或自动招募，不虚构评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/name;data=f.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old_task.encode(),new_task.replace('\n',nl.decode()).encode(),1)
        f.write_bytes(data)
    for b in prior['protected_bindings']:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='NEUTRAL_READABILITY_MATERIALS_PREPARED_BROWSER_AND_HUMAN_EVIDENCE_PENDING',
        record_binding=bind(RECORD),media_binding=bind(NS+'/media_result_v1.json'),numeric_binding=bind(NS+'/CPU_package_readback_v1.json'),
        public_archive_binding=ui['public_only_archive_binding'],interface_binding=bind(NS+'/public/index.html'),browser_block_binding=bind(NS+'/browser_runtime_block_v1.json'),
        next_gate_binding=bind(NS+'/next_local_acceptance_and_observation_gate_v1.json'),protected_bindings=prior['protected_bindings'],
        source_clips=6,speakers=4,trials=24,master_frames=1440,owned_processes_gone=True,browser_runtime_tested=False,
        human_responses=0,scores=None,human_study_ready=False,new_render_calls=0,new_model_calls=0,new_updates=0,GPU_required=False,
        human_readability_or_coordination_accepted=False))
    print(json.dumps(dict(status='PUBLISHED_PREPARATION_WITH_EXPLICIT_RUNTIME_AND_HUMAN_GAP',checked_bindings=len(checked),human_responses=0,browser_runtime_tested=False)))
if __name__=='__main__':main()
