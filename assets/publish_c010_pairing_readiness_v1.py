# -*- coding: utf-8 -*-
"""Read back pairing metadata, resolve existing media, publish bounded next action."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import os
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_existing_pairing_readiness_retry1_20261021'
SELF = 'assets/publish_c010_pairing_readiness_v1.py'
RECORD = 'paper-workbench/records/2026-10-21-c010-existing-pairing-readiness.md'
START = time.monotonic()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads((ROOT/path).read_text('utf8'))


def bind(path):
    digest = hashlib.sha256()
    with (ROOT/path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            require(time.monotonic()-START < 60, 'CPU60-second publication cap')
            digest.update(block)
    return dict(path=path, bytes=(ROOT/path).stat().st_size, sha256=digest.hexdigest())


def check(binding):
    require(bind(binding['path']) == binding, 'Frozen original input ' + binding['path'])


def save(name, value):
    with (ROOT/NS/name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return bind(NS+'/'+name)


def main():
    plan = read(NS+'/CPU_plan_v1.json')
    report = read(NS+'/readiness_and_handoff_v1.json')
    public = read(report['public_binding']['path'])
    private = read(report['private_binding']['path'])
    for b in plan['input_bindings']+[report[k] for k in ('public_binding','private_binding','CPU_binding','process_exit_binding')]:
        check(b)
    require(read(report['process_exit_binding']['path'])['returncode'] == 0, 'Actual CPU process exited')
    answers = {a['trial_id']:a for a in private['answer_key']}
    require(len(answers) == len(public['trials']) == 48, 'Unique trials/keys')
    use = Counter()
    by_group = defaultdict(list)
    captures = {(r['binding']['path'],r['binding']['sha256']):(r['recipe'],r['seed']) for r in plan['captures']}
    for trial in public['trials']:
        require(set(trial) == {'trial_id','source_group','alternatives','frames','fps','audio_attached','rendered'}, 'No recipe/key leakage in public trial schema')
        require(trial['frames'] == 60 and trial['fps'] == 15 and not trial['rendered'] and not trial['audio_attached'], 'Metadata only')
        key = answers[trial['trial_id']]
        components = private['components']
        sides = trial['alternatives']
        require(set(sides) == {'left','right'} and sides['left']['expression_component'] == sides['right']['expression_component'], 'Identical face anchor')
        e = components[sides['left']['expression_component']]
        require(e['channel_slice'] == [141,192] and e['source_index'] == key['source_index'], 'Exact face slicing')
        require(captures[(e['capture_binding']['path'],e['capture_binding']['sha256'])] == (key['recipe'],key['anchor_seed']), 'Face provenance')
        for side, parts in sides.items():
            g = components[parts['gesture_component']]
            recipe, seed = captures[(g['capture_binding']['path'],g['capture_binding']['sha256'])]
            require(recipe == key['recipe'] and g['source_index'] == key['source_index'] and g['channel_slice'] == [0,141], 'Same model/source body')
            require(g['frame_slice'] == e['frame_slice'] == [0,60] and g['stats_binding'] == e['stats_binding'] == plan['stats_binding'], 'Common timing/statistics')
            require((seed == key['anchor_seed']) == (side == key['matched_side']), 'Answer key matches original capture seed')
            use[(recipe,key['source_index'],seed,side == key['matched_side'])] += 1
        by_group[(key['recipe'],key['source_index'])].append(key)
    require(len(by_group) == 24 and all(len(v) == 2 and {a['matched_side'] for a in v} == {'left','right'} for v in by_group.values()), 'Every method/source opposite sides')
    require(len(use) == 96 and set(use.values()) == {1}, 'All gesture marginals balanced')
    # Read only the small authorized generation-bank identity/statistics arrays, never GT or audio features.
    launch = read('logs/e583_zero_expression_pipeline_20261021/launch_plan_v1.json')
    generation = launch['banks']['monitor_generation']
    check(generation)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    with np.load(ROOT/generation['path'], allow_pickle=False) as archive:
        actual_indices = archive['indices']
        require(np.array_equal(actual_indices, np.asarray([r['window_indices'] for r in plan['sources']])), 'Actual capture bank source order')
        with np.load(ROOT/plan['stats_binding']['path'], allow_pickle=False) as scoring:
            for name in ('aa_mean','aa_std','face_mean','face_std'):
                require(np.array_equal(archive[name],scoring[name]), 'Actual generation/scoring statistics identical')
    media = []
    for row in report['audio_inventory']:
        motion = Path(row['assets']['motion_path']['path'])
        raw_wave = motion.with_suffix('.wav').as_posix()
        require((ROOT/raw_wave).is_file(), 'Same-source raw waveform found')
        with wave.open(str(ROOT/raw_wave),'rb') as stream:
            rate = stream.getframerate()
            frames = stream.getnframes()
            header = dict(sample_rate=rate,samples=frames,channels=stream.getnchannels(),sample_width_bytes=stream.getsampwidth(),compression=stream.getcomptype())
        expected = row['temporal_manifest_row']['source']
        require(rate == expected['audio_sample_rate'] and frames == expected['audio_samples'], 'Raw waveform header matches original metadata')
        require((row['inferred_start_frame']+60)/15 <= frames/rate, 'Candidate segment fits in waveform')
        media.append(dict(source_index=row['source_index'],clip=row['clip'],raw_wave_binding=bind(raw_wave),header=header,
            original_cached_audio_path_missing=not row['assets']['audio_path']['exists'],
            original_cached_facial_path_missing=not row['assets']['facial_path']['exists'],
            source_BVH_present=row['assets']['motion_path']['exists'],
            audio_header_identity_verified=True,waveform_alignment_verified=False,
            inferred_start_frame=row['inferred_start_frame'],
            note='Original .wav available; missing legacy wave/facial cache paths do not mean all media are missing. Exact cache-window time correspondence still unverified.'))
    media_binding = save('source_order_stats_and_raw_wave_readback_v1.json', dict(status='PASS_BANK_ORDER_STATS_AND_EIGHT_RAW_WAVE_HEADERS',
        generation_bank_binding=generation,source_order_verified=True,statistics_identical=True,media=media,
        waveform_content_alignment_verified=False,raw_facial_GT_not_needed_for_generated_face_preview=True,
        rendered_trials=0,new_GPU_calls=0,new_model_calls=0,new_updates=0))
    for old in ('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json',
                'logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json'):
        require(read(old)['status'] == 'PILOT_NOT_PROMISING', 'Both negative screens retained')
    text = '''# C-010：既有输出配对与真实素材就绪核验

**已完成48对的元数据与CPU核验；尚未渲染联合人物、建立人评刺激或收集评分。本轮无模型前向、GPU或参数更新，不改E580/E583短筛失败。**

## 已实际完成

- 三模型×8源×2种子：六份step240捕获、48条原评分记录逐一SHA绑定；每份13数组的形状、有限性、硬前缀、历史衔接和60帧拼接全通过。原每例173指标/5985物理量保留，没有给交换后的组合重新评分或称为新模型输出。
- 实读生成bank索引，核对8源顺序及生成/评分统计量完全一致；15fps、60帧、4秒，末帧采样时刻59/15秒。姿态按`max(std,.01)`反归一化到47个轴角，脸部按原std还原51通道。
- 48对/96个组合选项均保留所有源与模型；每对脸部固定，手势来自同源同模型另一种子。每个手势恰好一次原配对、一次错配，原配对左右各24次，每模型各8次，源内两个锚点左右相反。匿名trial元数据与内部答案/组件来源分文件；未制作真正受控的参与者盲评包。
- 51通道索引、语义与唯一目标shape-key名称完全匹配；47关节/141个原BVH通道唯一。FBX和现有场景文件已绑定，尚未在Blender加载复核实际shape keys或身体重定向。

## 发现的实质风险

六份输出合计146,880个物理脸部系数中15,851个在0–1范围外（约10.79%），2,870/2,880帧至少有一项越界。旧脸部渲染器逐通道裁剪0–1，默认另把eyeWide乘0.25并封顶0.20，头部角度乘0.7并封顶22度。此处仅量化显示变换影响，不是新质量门槛；原系数和评分没有裁剪。

24个模型/源组合中，两种子的脸部均不完全相同；物理系数RMSE范围0.07882–0.09863，手势种子间测地RMS约0.3495–0.4006弧度。数值不同不代表可见、自然或协调，也不能据此证明实验有统计识别力。

旧身体视频只有骨架加表情系数曲线，旧脸部脚本只处理脸部场景，二者尚未完成同一人物的身体—脸部接线。交换手势时，头/颈姿态必须明确从身体轨迹重定向，不能残留脸部锚点种子的头部运动。必须先核验共同视角、显示传递和可见运动。

## 音频与素材边界

8份原BVH均存在。时间manifest引用的旧wave16k/facial52缓存路径在本地均缺失，但同源原始WAV全部找到，文件SHA及8份16kHz单声道PCM头的采样数与原metadata一致。不能把旧缓存路径缺失写成“没有音频”。生成脸部预览也不需要另读原始GT脸部JSON。

从缓存编号/stride推得候选起点均为第100帧，4秒片段均在WAV内；**这仍不是缓存窗口到波形的实际对齐证明**。还未逐帧验证该映射或读取音频内容做同步检查，暂不加声音，不能宣称口型/语音适配性。

## 执行与唯一下一步

首次CPU尝试在加载数组前因Windows虚拟环境重定向器的父进程检查停止，失败记录保留。修复版直接使用基础解释器启动隔离CPU进程，实际退出码0、约0.72秒，峰值RSS约57.9MiB；禁止模型、torch、Blender、网络和子进程。未将启动失败伪记为数据失败。

唯一下一步：选固定一个既有源片、固定两个组合，**实现并核验无声的统一身体—脸部预览适配器**。先实查rig/骨骼，再做可见运动检查；不重新生成动作、不训练、不扩批、不招募或上传。原负结果、默认推理保持。8个源、4位说话人、1训练初态、2生成种子；48对不能当作48个独立源。协调性与创新性仍未证实，不开始论文正文。

证据：[核验结果](../../logs/c010_existing_pairing_readiness_retry1_20261021/readiness_and_handoff_v1.json) · [匿名元数据](../../logs/c010_existing_pairing_readiness_retry1_20261021/trial_metadata_v1.json) · [顺序/统计与原WAV核验](../../logs/c010_existing_pairing_readiness_retry1_20261021/source_order_stats_and_raw_wave_readback_v1.json)。内部答案不作为参与者材料。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as stream:
        stream.write(text)
    notice = '> **2026-10-21 C-010既有输出配对CPU核验完成**：六捕获/48终点记录、48对平衡元数据、51脸部/47身体映射及8份原WAV头核对；约10.79%脸部系数会受旧裁剪影响。尚无联合渲染或人评，下一仅一个源片的无声身体—脸部预览适配，不新增模型调用或训练。见[记录]({link})。'
    old_queue = '- 当前唯一下一项为既有60帧输出的配对manifest与渲染/输入就绪CPU核对；协调性设计尚未执行，无新GPU或训练队列。'
    new_queue = '- [x] `P1` 完成六终点捕获/48原记录、48对平衡元数据与渲染/输入CPU就绪核验；未渲染或人评。[记录](records/2026-10-21-c010-existing-pairing-readiness.md)。\n- 当前唯一下一项为固定一个既有源片和两个组合，实现并核验无声统一身体—脸部预览适配器；实查rig/重定向与可见运动，无新模型输出、训练或外部人评队列。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name
        raw=path.read_bytes()
        nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name == 'PROGRESS.md':
            raw=line+raw
        else:
            cut=raw.index(nl)+len(nl)
            raw=raw[:cut]+nl+line+raw[cut:]
        if name == 'paper-workbench/tasks.md':
            require(raw.count(old_queue.encode()) == 1,'Unique current queue')
            raw=raw.replace(old_queue.encode(),new_queue.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    handoff = dict(status=report['status'],readiness_binding=bind(NS+'/readiness_and_handoff_v1.json'),
        extra_media_and_order_binding=media_binding,record_binding=bind(RECORD),
        next_task=report['next_task'],human_study_ready=False,training_ready=False,new_GPU_calls=0,
        new_model_calls=0,new_updates=0,manuscript_edited=False,original_negative_screens_unchanged=True,
        waveform_alignment_verified=False,anonymous_metadata_not_secure_participant_package=True)
    save('current_handoff_and_result_v1.json',handoff)
    save('publication_v1.json',dict(source_binding=bind(SELF),record_binding=bind(RECORD),
        handoff_binding=bind(NS+'/current_handoff_and_result_v1.json'),
        independent_pairing_readback_pass=True,source_order_stats_readback_pass=True,
        media_resolution_pass=True,original_worker_attempt_binding=bind('logs/c010_existing_pairing_readiness_20261021/CPU_process_exit_v1.json')))
    print(json.dumps(dict(status='PASS_PAIRING_MEDIA_AND_PUBLICATION',trials=48,waveforms=8,record=RECORD),ensure_ascii=False))


if __name__=='__main__':
    main()
