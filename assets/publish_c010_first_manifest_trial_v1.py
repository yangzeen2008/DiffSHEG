# -*- coding: utf-8 -*-
"""Deliver one actual complete trial; no coordination claim from media checks."""
from pathlib import Path
import hashlib,json,statistics
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_first_manifest_trial_20261021';OUT=ROOT/NS
SELF='assets/publish_c010_first_manifest_trial_v1.py';RECORD='paper-workbench/records/2026-10-21-c010-first-complete-shared-layout-trial.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+n)
def main():
    plan=read(NS+'/render_plan_v1.json');r=read(NS+'/render_receipt_v1.json');process=read(NS+'/CPU_process_exit_v1.json');encoding=read(NS+'/encoding_and_decode_receipt_v1.json');review=read(NS+'/agent_visual_review_v1.json')
    assert process['returncode']==0 and process['process_exited_and_reaped'] and r['rendered_images']==240 and encoding['all_240_rendered_images_included']
    assert review['all_four_sheets_viewed'] and review['decoded_frame30_viewed'] and review['human_ratings']==0
    for b in plan['input_bindings']+encoding['input_bindings']+encoding['frame_bindings']:check(b)
    try:assert abs(psutil.Process(process['pid']).create_time()-process['birth'])>.01
    except psutil.NoSuchProcess:pass
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    public=read(plan['original_trial_metadata_binding']['path'])['trials'][0];assert public['trial_id']==plan['trial_id']
    old=read(plan['integration_plan_binding']['path'])
    for side in ('left','right'):
        assignment=next(a for a in old['assignments'] if a['trial_id']==plan['trial_id'] and a['side']==side)
        assert assignment['expression_component']==public['alternatives'][side]['expression_component'] and assignment['gesture_component']==public['alternatives'][side]['gesture_component']
        assert assignment['composition_index']==plan['alternatives'][side]['composition_index']
    for p in ('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json','logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json'):assert read(p)['status']=='PILOT_NOT_PROMISING'
    means=encoding['mean_render_seconds_per_view'];whole_projection=5760*(means['body']+means['face'])/3600
    next_task='CPU-only freeze a small pairing-coordination pretest protocol before more rendering: exact participant question, cannot-judge response, source-level aggregation, neutral/blinded presentation and technical stop criteria. Reconcile against existing48 fixed trials and this completed media example. No recruitment, ratings, remaining47-trial render, models or training.'
    text=f'''# C-010：首个按原清单端到端完成的共同布局有声试次

**原48对清单第一行已成为完整可播放材料：60帧/15fps/4秒、两备选各身体与脸部，共240张真实CPU图；共同镜头、相对灯光和原左右分配保持，音视频完整解码通过。**

## 直接查看

- [完整有声A/B视频](../../{NS}/first_trial_shared_layout_with_audio_v1.mp4)：1920×800，各边同时显示身体和脸部；视频仅标A/B，不显示方法或原/交换配对答案。仍为诊断材料，未建立受控盲评发布包。
- [实际解码第30帧](../../{NS}/decoded_video_frame30_v1.png)。
- 全部60时刻/240图均进入四份复核图：[1–15](../../{NS}/all_frames_review_sheet_1_v1.png)、[16–30](../../{NS}/all_frames_review_sheet_2_v1.png)、[31–45](../../{NS}/all_frames_review_sheet_3_v1.png)、[46–60](../../{NS}/all_frames_review_sheet_4_v1.png)。

## 选择与数据保持

试次`t_0586655e84135c411edc`来自旧清单第一行，不按画面或分数选取；内部来源为zero方法/首源`1_wayne_0_111_111`/表情锚点144123。A/B分别沿用旧left/right组件引用；实际左右顺序由旧清单决定，没有为了演示把原配对移到某一固定侧。公开视频不加这些内部来源标签；本地研究记录及答案文件仍存在，所以不声称已安全盲化。

渲染只消费已保存step240捕获所对应的冻结姿态/表情，不运行生成模型。保留47源关节组合为43目标骨骼的既有重定向、静态根/腿、原51通道0–1裁剪与eyeWide乘0.25/封顶0.20；无头部角度缩放或封顶，无平滑、稳定或参考动作替换。

渲染前120姿态的实际皮肤/头部边界与前轮全96组合几何记录完全一致。三张外部TGA已在启动前SHA绑定，结束后复核；旧场景、数组、捕获、统计量、声音与相机输入不变。

身体480×600/四采样，脸部480×480/八采样，Cycles CPU四线程、随机种子0、AgX。镜头对所有源/方法均固定，本例两备选和两视图的相对灯光保持。实际映射角误差最大{r['max_mapped_angle_error_radians']:.9g}弧度，脸部值最大差{r['max_face_value_error']:.9g}；全部帧NDC边距至少{r['minimum_NDC_margin']:.6f}。工程接线阈值不代表质量验收。

## 编码和声音

240张图按原帧号合成；身体/脸部无缩放，编码前逐块像素与原图完全一致。最终H.264有损视频不声称逐像素不变；实际解码60帧/15fps/1920×800，视频与音轨0起点/4秒，完整音视频解码通过。

同一源片此前核验的AAC音轨直接复制，音频包SHA完全一致，无再次音频编码。单独64000采样WAV仍为字节精确原PCM；AAC有损，原生解码64512采样包含已知512采样尾填充，不能把AAC解码等同PCM字节精确。[编码与绑定证据](../../{NS}/encoding_and_decode_receipt_v1.json)。

四份全部帧复核图及实际解码第30帧已经查看，具体可见问题与边界见[目视记录](../../{NS}/agent_visual_review_v1.json)。逐帧实际头/手位置最大位移为{encoding['max_head_hand_frame_displacement_metres']:.6f}米，原输出保留未平滑；不将该值视为通过自然性或协调性的指标。没有人的评分、协调收益或生成口型同步结论。

## 资源与下一步

本轮渲染进程{process['elapsed_seconds']:.3f}秒，峰值RSS{process['peak_RSS_bytes']/2**20:.1f}MiB；单身体/脸部图平均{means['body']:.3f}/{means['face']:.3f}秒。以本例外推完整11520图约{whole_projection:.2f}小时，仍不含其他源/方法差异、编码和复核；没有启动其余47对。进程已退出，模型调用0、参数更新0、评分0，E580/E583负结果和论文正文保持。

下一项只做CPU研究执行协议：固定小规模配对协调性预试的问题、无法判断选项、源片级聚合、盲化呈现与技术停线，先说明这些材料怎样检验研究问题，再决定后续材料规模。不招募、不评分、不渲染其余47对、不训练。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    handoff=save('current_handoff_and_result_v1.json',dict(status='ONE_FROZEN_TRIAL_COMPLETE_SHARED_LAYOUT_AUDIO_MEDIA',trial_id=plan['trial_id'],frames=60,fps=15,duration_seconds=4,
        rendered_images=240,trial_count=1,remaining_trials_not_rendered=47,original_trial_order_and_alternatives_preserved=True,
        video_binding=encoding['video_binding'],PCM_binding=plan['PCM_binding'],plan_binding=bind(NS+'/render_plan_v1.json'),render_binding=bind(NS+'/render_receipt_v1.json'),
        geometry_preflight_binding=bind(NS+'/geometry_preflight_v1.json'),process_binding=bind(NS+'/CPU_process_exit_v1.json'),encoding_binding=bind(NS+'/encoding_and_decode_receipt_v1.json'),
        visual_review_binding=bind(NS+'/agent_visual_review_v1.json'),record_binding=bind(RECORD),new_model_calls=0,new_updates=0,ratings=0,
        full_48_trial_batch_started=False,human_study_ready=False,secure_blinding=False,coherence_assessed=False,perceptual_lip_sync_verified=False,
        original_negative_screens_unchanged=True,training_ready=False,manuscript_edited=False,next_task=next_task))
    notice='> **2026-10-21 C-010首个完整共同布局试次交付**：旧清单首行完成240张CPU图与4秒A/B有声视频，共同镜头/灯光及左右分配保持，完整解码与全帧复核通过；无新模型或训练。下一只固定配对协调性预试协议，不自动渲染其余47对或人评。见[视频与记录]({link})。'
    old_line='- 当前唯一下一项为原48对清单首行的完整共同布局有声试次：zero首源E1、原左右分配、60帧/两备选/两视图共240张CPU图，预先绑定外部贴图并完整编码解码复核；不扩48对整批、新模型输出、训练或人评。'
    new_line='- [x] `P1` 旧清单首行已完成240张CPU图/4秒共同布局A/B有声视频，原左右分配/声音包保持，全部帧与解码核验；无人的质量结论。[视频与记录](records/2026-10-21-c010-first-complete-shared-layout-trial.md)。\n- 当前唯一下一项为CPU固定小规模配对协调性预试执行协议：问题/无法判断选项、源片级聚合、盲化与技术停线；不招募、不评分、不渲染其余47对、不调用模型或训练。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old_line.encode())==1;raw=raw.replace(old_line.encode(),new_line.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in plan['input_bindings']+encoding['frame_bindings']:check(b)
    save('publication_v1.json',dict(source_binding=bind(SELF),handoff_binding=handoff,record_binding=bind(RECORD),all_bound_inputs_unchanged=True))
    print(json.dumps(dict(status='ONE_FROZEN_TRIAL_COMPLETE_SHARED_LAYOUT_AUDIO_MEDIA',video=encoding['video_binding'],remaining_trials=47)))
if __name__=='__main__':main()
