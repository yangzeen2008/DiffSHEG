# -*- coding: utf-8 -*-
"""Publish CPU pairing construction, with material/human readiness still pending."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_E9_pairing_readability_20261021'
OUT = ROOT / NS
RECORD = 'paper-workbench/records/2026-10-21-c010-E9-pairing-readability.md'


def bind(path):
    p = ROOT / path
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(path=path, bytes=p.stat().st_size, sha256=h.hexdigest())


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    protocol = json.loads((OUT / 'protocol_v1.json').read_text('utf8'))
    verification = json.loads((OUT / 'independent_roundtrip_verification_v1.json').read_text('utf8'))
    private = json.loads((OUT / 'private_components_and_answers_v1.json').read_text('utf8'))
    assert verification['status'] == 'PASS_INDEPENDENT_ARCHIVE_TO_PAYLOAD_ROUNDTRIP'
    assert verification['protocol_binding'] == bind(NS + '/protocol_v1.json')
    assert verification['verifier_binding'] == bind('assets/verify_c010_E9_pairing_readability_v1.py')
    assert not protocol['human_study_ready'] and not protocol['quality_accepted']
    for b in protocol['input_bindings'] + [protocol[k] for k in
            ('plan_binding', 'payload_binding', 'private_binding', 'public_metadata_binding')]:
        assert bind(b['path']) == b
    protected = [bind(path) for path in ('article/thesis_draft.md', 'article/experiment_results.md',
        'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json')]
    old = '- 当前唯一下一项为CPU固定独立的既有E9六源原配/跨种子交换手势可读性方案：边际保持、相同时间/音频、左右分配、源片聚合及逐源质量备注；不混入原48题、不招募/评分、新生成、GPU、训练或整批渲染。'
    assert (ROOT / 'paper-workbench/tasks.md').read_text('utf8').count(old) == 1
    assert not (ROOT / RECORD).exists()
    rows = ['| 源片 | 两种子表情差值RMSE | 两种子47关节旋转差RMS/度 | 动作幅度/GT |',
            '| --- | ---: | ---: | ---: |']
    for source, contrast in zip(private['sources'], private['contrasts']):
        assert source['source_id'] == contrast['source_id']
        rows.append(f"| {source['clip']} | {contrast['between_seed_expression_RMSE']:.4f} | {contrast['between_seed_pose_rotation_RMS_degrees']:.2f} | {source['quality_notes']['amplitude_GT_ratio']:.2f} |")
    text = '''# C-010：已有E9六源原配/交换的独立可读性设计

**已从真实归档构造12题、24组组合参数，并完成独立逐元素读回复核。原配和交换条件使用完全相同的表情/身体组件及次数；尚未检验人物画面能否保留这些差异，也未取得人的评分。**

这一步把C-010的“表情—手势配合”变成可具体检查的对照。若只比较不同模型的整体视频，人的偏好可能来自单独的动作流畅度。这里保持各组件材料的总体分布，只改变它们的配对关系；它仍是既有E9开发素材的诊断设计，不是新方法的效果证明。

## 对照如何组成

全部六个先前公开的开发源，固定100–159物理帧、60帧/15fps/4秒；保留144123和244123两个生成种子，原E172 batch4/E169 batch2及RK4/50输出不变。

| 固定表情锚点 | 原配 | 交换 |
| --- | --- | --- |
| E1 | E1＋G1 | E1＋G2 |
| E2 | E2＋G2 | E2＋G1 |

每源两题，一题两侧表情参数逐元素相同，身体动作来自不同种子。同源两题合起来，每份表情、每份身体动作在原配/交换条件各使用一次，四种E/G组合各出现一次。原配在A/B侧总计6/6，每源1/1，每个表情锚点3/3，各说话者内部也平衡。

G是前141维、47关节轴角，包含头部、躯干、手臂、手掌和手指；E是后51维表情系数。不是只交换手。没有时间平移、平滑、重采样或幅度缩放；原配组合与原始60帧归档逐元素一致。已输出12份表情、12份身体参数的归一化与反归一化组件，以及24组归一化组合，共72个数组、约2.79MB。

音频仅核验全部六份源WAV完整SHA、单声道16kHz/16bit PCM头和统一裁剪区间：以floor(100×16000/15)=106666为首样本，固定64000样本。相对100/15秒的起点舍入误差约−0.042毫秒，两侧必须使用同一裁剪；本轮没有导出六份PCM或声画视频。

## 从原始归档重新读回，而非只检查清单

独立复核程序重新加载E169/E172原NPZ，逐帧索引首窗0:30及后三窗20:30，验证12份源组件、24组组合与导出NPZ的全部72数组。归一化参数、反归一化参数均逐元素一致，dtype/形状/内容SHA一致；没有重新估计统计量。原始输入、旧48题协议的SHA保持不变。

''' + '\n'.join(rows) + '''

表情差值是原始51通道系数RMSE；身体差值是同帧47关节SO(3)测地角RMS。这些非零数值只排除“两个种子实际相同”，没有可感知差异阈值，也不代表看得出协调差异。Scott101/Solomon57少动、全六源仍有残余加速度偏高等质量备注完整保留，没有筛掉不利源。

## 后续评分能解释什么

问题仍是“在同一段语音下，哪一侧的面部表情与头部、手势配合得更协调？”，保留A/B、差不多、无法判断。没有把原配设为正确答案或保证原配更好。

未来每题按选原配+1、选交换−1、差不多0；无法判断保留原因并记缺失。只有同源两个锚点都可判断时才算其均值，同时报告每源平局/无法判断率。六源等权展示，保留四位说话者分组；重叠窗口、两个种子、重复评分都不能膨胀为独立源。若一个人始终偏好G1，两个相反锚点的符号在平均时抵消；这只是设计性质，不能保证真实观察者行为或排除交互混杂。

这是与原三配方48题独立的新命名空间。没有沿用其144条评分目标、6×24场次安排或进阶门槛。尚未固定新样本量、招募、正式统计检验或验收阈值。本轮没有创建答题记录或模拟人的回答。

## 尚待解决的实质卡点

参数组件的边际保持，不能直接推出像素边际保持：相同表情在不同头部姿态下可能被遮挡，表情裁剪/眼部限幅也可能压缩差异。因此目前只能判“对照构造通过”，人评材料和质量仍未就绪。公开字段清单仅含不透明ID、A/B素材占位及播放参数，不含答案/种子/路径；本地仓库与确定性ID不构成安全盲法或可发布服务。

下一唯一项是CPU核对全部24组合的既有人物映射、表情限幅前后差异和统一音频裁剪契约，固定不改参数的单例诊断输入。之后才考虑按源列表第一个Wayne22/首锚点制作一次原配/交换预览；本轮不启动整批渲染。

E580/E583仍为PILOT_NOT_PROMISING，旧E9未升级为合格基线。本轮GPU、模型调用、权重加载、参数更新、人物渲染、评分均为0，未访问sealed holdout，未改论文正文。

- [冻结方案与输入绑定](../../logs/c010_E9_pairing_readability_20261021/protocol_v1.json)
- [72个真实组件及组合数组](../../logs/c010_E9_pairing_readability_20261021/component_and_composition_arrays_v1.npz)
- [独立原始归档读回复核](../../logs/c010_E9_pairing_readability_20261021/independent_roundtrip_verification_v1.json)
- [本地呈现字段清单，尚无视频](../../logs/c010_E9_pairing_readability_20261021/public_trial_metadata_v1.json)
- [内部来源、质量备注与配对答案](../../logs/c010_E9_pairing_readability_20261021/private_components_and_answers_v1.json)
'''
    with (ROOT / RECORD).open('x', encoding='utf8', newline='\n') as f:
        f.write(text)
    notice = '> **2026-10-21 C-010旧E9独立配对构造完成**：全六源/两锚点形成12题24组合，72个真实数组经原始归档读回逐元素通过；原配/交换边际材料与次数一致、A/B各6。尚无人评或人物可读性验收；下一CPU查映射/限幅和音频裁剪。见[方案与实物]({link})。'
    new = '- [x] `P1` 旧E9独立六源原配/跨种子交换设计及真实数组完成：12题24组合、边际与A/B平衡、72数组独立原始归档读回通过；保留全源质量限制，未评分/渲染。[方案与实物](records/2026-10-21-c010-E9-pairing-readability.md)。\n- 当前唯一下一项为CPU核对旧E9全部24组合的既有人物映射/表情限幅前后差异及同源音频裁剪契约，固定首源Wayne22/首锚点的单例原配/交换诊断输入；不改生成参数、不启动人物整批渲染、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        p = ROOT / name
        raw = p.read_bytes()
        nl = b'\r\n' if b'\r\n' in raw else b'\n'
        line = notice.format(link=('../' if name.startswith('paper-workbench/') else '') + RECORD).encode() + nl + nl
        if name == 'PROGRESS.md':
            raw = line + raw
        else:
            cut = raw.index(nl) + len(nl)
            raw = raw[:cut] + nl + line + raw[cut:]
        if name == 'paper-workbench/tasks.md':
            assert raw.count(old.encode()) == 1
            raw = raw.replace(old.encode(), new.replace('\n', nl.decode()).encode(), 1)
        p.write_bytes(raw)
    for b in protected:
        assert bind(b['path']) == b
    save('current_handoff_and_result_v1.json', dict(
        status='E9_SIX_SOURCE_PAIRING_ARRAYS_AND_CPU_DESIGN_COMPLETE_NOT_HUMAN_READY',
        protocol_binding=bind(NS + '/protocol_v1.json'),
        independent_verification_binding=bind(NS + '/independent_roundtrip_verification_v1.json'),
        record_binding=bind(RECORD), publisher_binding=bind('assets/publish_c010_E9_pairing_readability_v1.py'),
        protected_bindings=protected, source_count=6, speakers=4, trials=12, compositions=24,
        payload_arrays=72, original_A=6, original_B=6, human_study_ready=False, quality_accepted=False,
        new_model_calls=0, new_updates=0, render_calls=0, ratings=0, manuscript_edited=False,
        next_task='CPU-only: all24 existing renderer mapping/clamp sensitivity and shared source audio crop contract; freeze first-source/first-anchor single-preview inputs.'))
    print('PUBLISHED E9_SIX_SOURCE_PAIRING_ARRAYS_AND_CPU_DESIGN_COMPLETE_NOT_HUMAN_READY')


if __name__ == '__main__':
    main()
