# -*- coding: utf-8 -*-
"""Record a bounded primary-method review; no manuscript, model or experiment changes."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_primary_neighbor_review_20261021'
RECORD='paper-workbench/records/2026-10-21-c010-primary-method-and-coordination-gap.md'
SELF='assets/record_c010_primary_neighbor_review_20261021.py'


def bind(path):
    h=hashlib.sha256();size=0
    with (ROOT/path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block);size+=len(block)
    return dict(path=path,bytes=size,sha256=h.hexdigest())


def read(path):return json.loads((ROOT/path).read_text(encoding='utf8'))


def save(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8') as stream:json.dump(obj,stream,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)


def main():
    out=ROOT/NS;out.mkdir(exist_ok=False)
    methods=[dict(name='Match-TTSG',version='arXiv2310.05181v2',url='https://arxiv.org/html/2310.05181',
        reviewed_sections=['3','4.1','4.2','5'],task='Text to joint speech acoustics and upper-body skeletal motion; no synthesized face, gaze, lip or fingers.',
        mechanism='A unified1D U-Net with Transformers transports concatenated acoustic and motion features. SM holds the new architecture while changing the training regime; MA uses OT-CFM.',
        evaluation='Separate unimodal realism and matched-versus-mismatched cross-modal appropriateness studies. Do not import these task-specific numerical scores into DiffSHEG.',
        implication='Joint-distribution and FM gesture generation are established; a coordination question is distinct from per-modality reconstruction.'),
        dict(name='EMODY Flow',version='arXiv2609.16011v1',url='https://arxiv.org/html/2609.16011',
        reviewed_sections=['3.1-3.4','4.1-4.3','5','AppendixA.1-A.4'],task='Audio/emotion conditioned SMPL-X body and FLAME face via separately trained parallel DiT flows.',
        mechanism='Auxiliary emotion classification helps body control; facial emotion separation remains weak. Approximate35M parameter count is per generator, not the complete two-model system.',
        evaluation='Body-face coordination is explicitly unmeasured; baselines are quoted rather than rerun. Frame shuffle and Gaussian postprocessing must not be represented as a pure untreated FM result.',
        implication='Neither joint FM nor adding an emotion classifier is new here. A published emotion-label failure is not evidence that this project ignores its expression input.')]
    old=read('logs/e584_existing_three_arm_comparison_20261021/current_handoff_and_result_v1.json')
    local_paths=['paper-workbench/records/2026-09-25-directed-fm-neighbor-source-audit.md',
        'paper-workbench/records/2026-08-30-directed-joint-fm-novelty.md',
        'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/README.md',
        'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json',
        'assets/render_rocketbox_expression_video.py','assets/create_boundary_blind_review.py']
    evidence=save('primary_method_review_v1.json',dict(status='TWO_PRIMARY_METHOD_EXPERIMENT_REVIEWS_COMPLETED',
        accessed_date='2026-10-21',papers=methods,review_method='Read primary arXiv HTML methods, experiments and limitations; EMODY implementation appendix also read.',
        no_repository_reproduction=True,no_exhaustive_priority_search=True,local_source_bindings=[bind(x) for x in local_paths],
        existing_three_arm_handoff_binding=bind('logs/e584_existing_three_arm_comparison_20261021/current_handoff_and_result_v1.json'),
        paper_primary_claims_are_not_project_results=True,new_GPU_calls=0,new_updates=0,manuscript_edited=False))
    proposal=dict(status='DESIGN_ONLY_NOT_STIMULI_OR_HUMAN_EVALUATION',
        new_question='Does the original pairing of generated expression and gesture carry perceptible coherence beyond their individual realism?',
        scope='Exploratory evaluation on the existing all8 exposed sources, all3 trained recipes and both generation seeds; never relabel E580/E583 failures.',
        proposed_pairing='Within each model and audio source, compare E_seed1/G_seed1 versus E_seed1/G_seed2, and E_seed2/G_seed2 versus E_seed2/G_seed1. Balance left/right identities and retain all sources.',
        proposed_trial_count=48,proposed_audio_sources=8,models=['x0','velocity','zero'],generation_seeds=[144123,244123],
        marginal_balance='Each expression anchor is identical across its alternatives; both gesture samples appear once matched and once shuffled across the balanced blocks. Audio/content identity is unchanged.',
        controls='No cross-source swaps, time shifts, GT substitutions, selective smoothing or best-seed selection. Original unimodal metrics remain alongside any future coordination result.',
        limitations='Only2 generated samples per source,1 training initialization,4 speakers; pairings and repeated viewers are not independent new source clips. Near-identical expressions or imperceptible differences can make the control uninformative.',
        readiness_requirements=['Hash-bind all6 terminal capture archives and all48 terminal source/seed records.',
            'Verify60 committed frames,15fps, source identity, physical denormalization, canonical47-joint body mapping and51 face-channel ordering.',
            'Revalidate available face rig and body rendering integration; inspect equivalent framing and visible motion before building a study.',
            'Audit clipping, eye-safety and head-motion transfers in old renderers. A shared declared display transfer never replaces raw metric scoring.',
            'Verify original waveform alignment before adding audio. Silent previews cannot establish lip sync or speech appropriateness.',
            'Separate method/pairing answer keys from participant views; define statistical unit and evaluation procedure before collecting ratings.'],
        next_task='One CPU-only existing-capture pairing manifest and renderer/input readiness inventory together; report actual gaps, no model call or new training.',
        actual_trials_rendered=0,actual_ratings_collected=0,human_study_ready=False,new_model_calls=0,new_GPU_calls=0,new_updates=0,
        contact_participants=False,upload_or_publish_stimuli=False,default_promotion=False)
    proposal_binding=save('existing_output_coordination_design_v1.json',proposal)
    text='''# C-010：两篇近邻原始方法复核与协调性缺口

**完成看板中Match-TTSG、EMODY Flow的方法/实验核对；不新增实验编号，不写论文正文，不启动训练。系统穷尽查新、外部代码复现与创新证明仍未完成。**

## 原始来源确认

- [Match-TTSG原文§3–5](https://arxiv.org/html/2310.05181)：统一1D U-Net/Transformer联合生成声学与骨架动作，不生成脸部。其SM/MA对照区分新架构与训练方式，评价又区分单模态真实感和配对/错配的跨模态适配性。它限制“首次多模态联合FM”的主张，也说明联合价值不能只由各模态重建误差概括。
- [EMODY Flow原文§3–5及附录A](https://arxiv.org/html/2609.16011)：独立训练并行身体/脸部DiT；情绪分类辅助在身体有效，脸部仍有困难。约35M是每个生成器的参数量。正文承认未测身体—脸部协调性；有帧打乱和平滑处理，外部基线未重跑，不能移植数值或当作本项目无处理对照。

以上为作者方法与实验范围，不是本项目复现或性能结论。未改既有BibTeX，未采用其跨数据集倍率、FGD或人评分数作为我们的结果。EMODY的弱情绪标签现象也不能直接当作本模型未使用表情输入的根因。

## 对现有结果的新判断

E580/E583短筛失败以及E584三组脸部/姿态取舍保持。它们尚未测试“生成脸部与手势的配对是否更协调”。这是一个独立的剩余研究问题，不是撤换原误差门槛，也不是已经发现协调性收益。近邻论文的结论不能替本模型证明这一点。

下一步优先复用原输出构造可审阅的协调性对照，而不是据负结果继续堆loss、模仿情绪分类器或扩大训练。该方向的价值在于测量联合生成原本要解决的问题；配对评价本身已有先例，不能包装为新发明。

## 一个具体、有限的后续设计

同一模型、同一音频源内，用两个生成种子做两组平衡对照：固定E1比较G1/G2，再固定E2比较G2/G1。原配对与错配拥有相同脸部和手势边际素材，音频内容不变；不能跨源片换脸、错开时间来制造容易识别的失配。三模型×8源×2表情锚点，共拟议48对；左/右与模型名称应隐藏。

只有两个种子、一个训练初态、四位说话人，不能把48对或重复评分当48个独立源。若表情变化太小、映射异常或没有可见配对差异，实验可能缺乏识别力，不能由“未偏好原配对”推出结构无用。当前只是设计，未生成刺激或收集评分。

## 已发现的真实接线风险

仓库已有Rocketbox的51通道映射、场景和表情渲染脚本，不能再笼统说“没有脸部资产”。但旧渲染器默认使用眼部安全变换，并有头部缩放/限幅选项；不能原样用于协调性对照而不记录。新60帧输出必须先物理反归一化并核验身体—脸部映射、共同视角和时间。音频对齐未核验前只允许明确标注的无声预览，不能声称口型同步。

当前唯一下一项：**一次CPU只读的既有输出配对manifest与渲染/输入就绪核对**，把能用的东西和真实缺口一起交付。不重新生成、不训练、不发招募或外部消息，不预称盲评已就绪。原质量门槛和默认推理保持。

这是一条后续评价假设，不是已证创新。其余方向、detach、前缀一致公式效应和正式同口径质量/效率证据仍按原边界保留。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as stream:stream.write(text)
    with (out/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:
        stream.write('# C-010原始近邻复核完成\n\n已补核两篇原始论文的方法、实验和局限，下一项为既有输出的配对manifest及渲染就绪核对；本轮无GPU/更新，不改原负结果。\n\n[详细研究记录](../../'+RECORD+') · [来源证据](primary_method_review_v1.json) · [未执行的协调性设计](existing_output_coordination_design_v1.json)\n')
    summary=bind(NS+'/result_summary_zh.md')
    notice='> **2026-10-21 C-010近邻原始方法核对完成**：补读Match-TTSG/EMODY的方法、实验与局限；确认单模态保真度和联合协调性是不同问题，现有短筛不改判。下一仅CPU既有输出配对manifest及渲染/输入就绪核对，不训练。见[研究记录]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/tasks.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    old_text='仍须读Match-TTSG/EMODY全文、扩展系统查新，并做方向/条件/梯度消融后才能冻结创新表述。'
    new_text='Match-TTSG方法/实验及EMODY方法/实验/实现附录已补核，见[当前原文复核](records/2026-10-21-c010-primary-method-and-coordination-gap.md)；系统数据库/引用链查新、外部复现与方向/条件/梯度及协调性证据仍不足，创新表述不冻结。'
    assert raw.count(old_text.encode())==1
    raw=raw.replace(old_text.encode(),new_text.encode(),1)
    heading='## 当前执行状态（覆盖下方历史进展中的旧“下一步”）'.encode()
    done='- [x] `P1` 补核Match-TTSG/EMODY原始方法、实验与局限；仅完成两篇指定近邻阅读，不代表系统查新或创新已证。[记录](records/2026-10-21-c010-primary-method-and-coordination-gap.md)。'
    queue='- 当前唯一下一项为既有60帧输出的配对manifest与渲染/输入就绪CPU核对；协调性设计尚未执行，无新GPU或训练队列。'
    assert raw.count(heading)==1
    raw=raw.replace(heading,heading+nl+nl+done.encode()+nl+queue.encode(),1);path.write_bytes(raw)
    save('current_handoff_and_result_v1.json',dict(status='PRIMARY_NEIGHBOR_METHOD_REVIEW_COMPLETE_NEXT_EXISTING_OUTPUT_PAIRING_READINESS',
        evidence_binding=evidence,design_binding=proposal_binding,record_binding=bind(RECORD),summary_binding=summary,
        next_task=proposal['next_task'],training_ready=False,human_study_ready=False,new_GPU_calls=0,new_updates=0,
        original_negative_screens_unchanged=True,systematic_novelty_search_complete=False,manuscript_edited=False))
    save('publication_v1.json',dict(source_binding=bind(SELF),record_binding=bind(RECORD),summary_binding=summary,
        handoff_binding=bind(NS+'/current_handoff_and_result_v1.json')))
    print(json.dumps(dict(status='PRIMARY_NEIGHBOR_REVIEW_SAVED',record=bind(RECORD),next_task=proposal['next_task']),ensure_ascii=False))


if __name__=='__main__':main()
