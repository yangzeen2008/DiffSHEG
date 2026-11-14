# -*- coding: utf-8 -*-
"""Freeze a feasibility protocol and counterbalanced schedules from real48 trials."""
from pathlib import Path
import collections,hashlib,json,time
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_coordination_pretest_protocol_retry1_20261021';OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021';SELF='assets/prepare_c010_coordination_pretest_protocol_v2.py'
RECORD='paper-workbench/records/2026-10-21-c010-coordination-pretest-protocol.md'
QUESTION='在同一段语音下，哪一侧的面部表情与头部、手势配合得更协调？'
INSTRUCTION='请比较各部分的相互配合，不猜生成方式，也不要只按动作幅度大小或某一侧单独的流畅程度选择。没有明显差异可选“差不多”；看不清、听不清或不理解任务可选“无法判断”。'
CHOICES=[dict(value='A',label='A更协调'),dict(value='B',label='B更协调'),dict(value='tie',label='差不多'),dict(value='cannot_judge',label='无法判断')]
METHODS=['x0','velocity','zero']
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+n)
def main():
    started=time.monotonic();assert not OUT.exists(),'Exclusive protocol namespace'
    public=read(OLD+'/trial_metadata_v1.json');key=read(OLD+'/private_component_provenance_and_answer_key_v1.json');old=read(OLD+'/CPU_plan_v1.json')
    answers={r['trial_id']:r for r in key['answer_key']};trials={r['trial_id']:r for r in public['trials']}
    assert len(answers)==len(trials)==48
    first=read('logs/c010_first_manifest_trial_20261021/current_handoff_and_result_v1.json');audio=read('logs/c010_remaining_sources_audio_20261021/current_handoff_and_result_v1.json')
    assert first['trial_id']==public['trials'][0]['trial_id'] and first['rendered_images']==240 and not first['human_study_ready'] and audio['total_sources_verified']==8
    inputs=[bind(p) for p in (SELF,OLD+'/trial_metadata_v1.json',OLD+'/private_component_provenance_and_answer_key_v1.json',OLD+'/CPU_plan_v1.json',
        'logs/c010_first_manifest_trial_20261021/current_handoff_and_result_v1.json','logs/c010_remaining_sources_audio_20261021/current_handoff_and_result_v1.json',
        'paper-workbench/records/2026-10-21-c010-primary-method-and-coordination-gap.md')]+[first[k] for k in ('video_binding','encoding_binding','visual_review_binding')]+[audio['all_source_audio_manifest_binding'],audio['trial_audio_binding']]
    for b in inputs:check(b)
    pairs={(s,m):[r for r in answers.values() if r['source_index']==s and r['recipe']==m] for s in range(8) for m in METHODS}
    assert all(len(rows)==2 and {r['matched_side'] for r in rows}=={'left','right'} and {r['anchor_seed'] for r in rows}=={144123,244123} for rows in pairs.values())
    forms={'F0':[],'F1':[]}
    # Pick by metadata only: balanced sides within each method and speaker, no output-dependent selection.
    for s in range(8):
        for j,m in enumerate(METHODS):
            side='left' if (s+j)%2==0 else 'right'
            for form,wanted in (('F0',side),('F1','right' if side=='left' else 'left')):
                forms[form].append(next(r['trial_id'] for r in pairs[(s,m)] if r['matched_side']==wanted))
    assert set(forms['F0']).isdisjoint(forms['F1']) and set(forms['F0']+forms['F1'])==set(trials)
    private_slots=[];public_slots=[];summaries=[]
    for participant_index in range(6):
        slot=f'P{participant_index+1:02}';form='F0' if participant_index%2==0 else 'F1';ordered=[];last_source=None
        for block in range(3):
            chosen=[]
            for s in range(8):
                m=METHODS[(s+block+participant_index)%3]
                chosen.append(next(t for t in forms[form] if (answers[t]['source_index'],answers[t]['recipe'])==(s,m)))
            chosen.sort(key=lambda t:hashlib.sha256(('C010_PRETEST_v1|'+slot+'|'+t).encode()).hexdigest())
            if last_source==answers[chosen[0]]['source_index']:chosen=chosen[1:]+chosen[:1]
            ordered+=chosen;last_source=answers[chosen[-1]]['source_index']
        assert len(ordered)==len(set(ordered))==24 and set(ordered)==set(forms[form])
        assert all(answers[a]['source_index']!=answers[b]['source_index'] for a,b in zip(ordered,ordered[1:]))
        for block in range(3):assert {answers[t]['source_index'] for t in ordered[block*8:block*8+8]}==set(range(8))
        for m in METHODS:
            subset=[answers[t] for t in ordered if answers[t]['recipe']==m];assert len(subset)==8 and collections.Counter(r['matched_side'] for r in subset)=={'left':4,'right':4}
        for speaker in (1,2,3,4):
            subset=[answers[t] for t in ordered if old['sources'][answers[t]['source_index']]['source_speaker_id']==speaker]
            assert len(subset)==6 and collections.Counter(r['matched_side'] for r in subset)=={'left':3,'right':3}
        assert collections.Counter(answers[t]['matched_side'] for t in ordered)=={'left':12,'right':12}
        private_slots.append(dict(slot=slot,form_id=form,trial_ids=ordered))
        public_slots.append(dict(session_slot=slot,form_id=form,trials=[dict(order=i+1,trial_id=t,media_asset_id='v_'+hashlib.sha256(('C010_media_v1|'+t).encode()).hexdigest()[:24]) for i,t in enumerate(ordered)]))
    counts=collections.Counter(t for p in private_slots for t in p['trial_ids']);assert set(counts.values())=={3} and len(counts)==48
    for form,ids in forms.items():summaries.append(dict(form_id=form,trials=24,matched_side_counts=dict(collections.Counter(answers[t]['matched_side'] for t in ids)),anchor_counts={str(k):v for k,v in collections.Counter(answers[t]['anchor_seed'] for t in ids).items()}))
    OUT.mkdir()
    allocation=save('private_allocation_and_answer_join_v1.json',dict(status='PLANNED_ONLY_NO_SESSIONS',forms=forms,sessions=private_slots,answers=answers,form_summaries=summaries,
        contains_answers=True,never_serve_to_participants=True,original_answer_key_binding=bind(OLD+'/private_component_provenance_and_answer_key_v1.json')))
    schedule=save('planned_public_session_schedules_v1.json',dict(status='UNRELEASED_PLANNED_SCHEDULES',sessions=public_slots,planned_sessions=6,trials_each=24,
        media_ready=False,participant_package_exists=False,no_answer_or_method_fields=True))
    response_schema={
        '$schema':'https://json-schema.org/draft/2020-12/schema','title':'C010 pretest response v1; schema only, no collected observations',
        'type':'object','additionalProperties':False,'required':['protocol_sha256','media_sha256','session_slot','trial_id','choice','complete_playbacks','playback_error','elapsed_ms','cannot_judge_reason'],
        'properties':{'protocol_sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},'media_sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},'session_slot':{'enum':[s['session_slot'] for s in public_slots]},
            'trial_id':{'enum':list(trials)},'choice':{'enum':['A','B','tie','cannot_judge']},'complete_playbacks':{'type':'integer','minimum':0,'maximum':3},
            'playback_error':{'type':'boolean'},'elapsed_ms':{'type':'integer','minimum':0},'cannot_judge_reason':{'enum':[None,'audio_or_display','movement_unreadable','instructions_unclear','other']}}}
    response_schema['allOf']=[{'if':{'properties':{'choice':{'const':'cannot_judge'}}},'then':{'properties':{'cannot_judge_reason':{'enum':['audio_or_display','movement_unreadable','instructions_unclear','other']}}},'else':{'properties':{'cannot_judge_reason':{'const':None}}}}]
    schema=save('response_schema_v1.json',response_schema)
    protocol=dict(version='C010_PRETEST_v1',status='CPU_DESIGN_FROZEN_NOT_HUMAN_STUDY_READY',input_bindings=inputs,
        purpose='Feasibility of evaluating face/head/gesture coordination; not confirmatory efficacy, novelty or training admission.',
        local_design_freeze_not_public_preregistration=True,one_diagnostic_example_seen_before_freeze=True,
        question=QUESTION,instructions=INSTRUCTION,choices=CHOICES,
        sample_plan=dict(planned_session_starts=6,trials_per_session=24,total_planned_responses=144,forms=2,sessions_each_form=3,
            rationale='Three planned sessions per complementary form for workflow and readability checks. Practical fixed feasibility budget, no effect-size or power claim.',
            assignment='Enrollment order P01..P06 alternates F0/F1; no replacements or extra starts based on choices.',
            eligibility='No prior access to original/shuffled answers; self-reported ability to understand instructions and English clip audio; functional audio/display.',
            comprehension='Before scored trials, identify that the task concerns cooperation among modalities, rather than largest movement or guessing generator. At most2 instruction attempts; unsuccessful slots retained as non-starts, not silently replaced.',
            developer_smoke_or_author_feedback_excluded=True),
        presentation=dict(one_composite_video=True,labels=['A','B'],body_resolution=[480,600],face_resolution=[480,480],layout_resolution=[1920,800],fps=15,frames=60,duration_seconds=4,
            synchronized_single_audio=True,max_complete_playbacks=3,enable_choices_only_after_complete_playback=True,breaks_after_trials=[8,16],
            fixed_common_cameras_lights_and_transfer=True,original_left_right_assignments_unchanged=True,
            each_source_method_only_one_anchor_per_participant=True,three_blocks_each_source_once=True,no_adjacent_same_source=True,
            remove_diagnostic_footer_for_participant_export_without_changing_rendered_panels=True),
        outcomes=dict(primary=['Completed protocol-valid trials /144 scheduled, plus initiated and completed sessions /6 planned.',
            'Cannot-judge rate Q: for each participant/source, fraction cannot_judge among objective-valid submitted trials (max3); mean participants within source, then equal mean over8 sources. Report every denominator and missing cell.'],
            source_nesting='8 exposed source clips nested in4 speakers, not48 independent sources or144 independent observations.',
            valid_response='Assigned trial; immutable protocol/media hash; at least1 complete playback; no objective playback error; exactly one schema-valid final choice. Self-reported cannot-judge is retained, not excluded.',
            secondary=['Tie and cannot-judge reason rates, per-source/per-form counts; playback failures; session completion and timings.'],
            exploratory_preference='A/B mapped by private answer key to +1 original or -1 shuffled; tie=0; cannot_judge=NA. Average within method/source/form, then equally across two forms, then equally across8 sources. Missing form -> cell missing, never impute0. Display complete-cell counts and unavailable rates.',
            no_forced_choice_only_success_rate=True,no_pvalues_or_effectiveness_claims=True,no_posthoc_power=True,no_formal_training_decision=True,
            null_or_tie_does_not_prove_conditional_independence=True,feasibility_pass_does_not_establish_perceptual_sensitivity=True),
        progression=dict(local_practical_thresholds_not_validated_scientific_cutoffs=True,
            feasible_requires=['No unresolved critical technical/assignment/answer-leak issue.','At least5 of6 planned sessions finish24 objective-valid trials.',
                'At least130 of144 scheduled trials objective-valid (>=90%).','Q <=0.20, all8 source rates available, each source covered by both forms and at least4 participants.'],
            never_require_positive_original_preference_or_method_ranking=True,
            failure_action='Record feasibility failure/incompleteness; repair wording, presentation or instrumentation in a new version before new sessions. Do not infer architecture useless or expand training.',
            no_score_dependent_enrollment_extension=True),
        stopping=dict(critical=['Media hash/left-right/component mismatch','Missing or corrupt body/face frame or audio; wrong duration/fps/start','Answer/method/seed exposed to participant','Display, instructions or software materially changed during a session'],
            action='Stop affected session, retain prior records with technical flags, no silent media substitution or deletion. Version the repair; do not pool across changed protocol/media versions.',
            ordinary_tie_or_cannot_judge_not_participant_failure=True,do_not_exclude_based_on_preference_or_fast_time_alone=True,
            unresolved_selfreported_audio_or_display_issue='Record cannot_judge reason and pause session for hardware check; no forced alternate answer.'),
        blinding=dict(participant_allowlist=['Instructions and four response labels','Opaque trial/media IDs and actual required video assets','Collector with opaque session ID and response schema'],
            deny=['recipe','seed','anchor_seed','matched_side','shuffled_gesture_seed','answer_key','source_index','capture_binding','local repository paths','filenames encoding methods or matched status'],
            private_key_never_in_HTML_JS_metadata_or_participant_network=True,entire_repository_must_not_be_served=True,
            analysis_join_after_feasibility_rules_applied=True,investigators_not_claimed_blinded=True,not_secure_blinding_yet=True),
        current_readiness=dict(complete_rendered_trials=1,total_trials=48,missing_full_rendered_trials=47,source_audio_verified=8,
            participant_release_ready_trials=0,needs_neutral_footer_export=True,collector_implemented=False,participant_package_implemented=False,
            participants=0,responses=0,model_calls=0,parameter_updates=0),
        allocation_binding=allocation,schedule_binding=schedule,response_schema_binding=schema,
        sources=[dict(url='https://arxiv.org/html/2310.05181',section='4.2',use='Separate unimodal realism from pair appropriateness; existing matched/mismatched precedent. Our four options and feasibility plan are adaptations, not that published scale.'),
            dict(url='https://arxiv.org/html/2308.12646',section='3 and4',use='Distinguish human-likeness and appropriateness; shared presentation and counterbalancing precedent. Their cross-utterance speech swap differs from our within-source seed exchange.'),
            dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC5076380/',section='Pilot sample rationale and feasibility objectives',use='General feasibility rationale only, not a clinical-trial compliance claim or endorsement of N6; official search extract available, direct full-text fetch challenged.')])
    protocol_binding=save('protocol_v1.json',protocol)
    assert all(not any(k in row for k in protocol['blinding']['deny']) for session in public_slots for row in session['trials'])
    audit=save('actual_manifest_allocation_audit_v1.json',dict(status='PASS_REAL48_TRIAL_SCHEDULE_AUDIT',original_trial_count=48,
        sessions_planned=6,trials_per_session=24,planned_rows=144,unique_trial_count=48,repeats_each_trial=3,
        per_session_matched_side_counts=dict(left=12,right=12),per_session_per_method_side_counts=dict(left=4,right=4),per_session_per_speaker_side_counts=dict(left=3,right=3),
        forms=summaries,all_original_trial_sides_unchanged=True,every_participant_sees_each_source_method_once=True,no_adjacent_same_source=True,
        three_blocks_each_eight_sources=True,no_responses_fabricated=True,participants=0,responses=0,rendered_trials_available=1,participant_release_ready_trials=0,
        source_clips=8,speakers=4,training_initializations=1,generation_seeds=2,external_recruitment=False,new_model_calls=0,new_updates=0,render_calls=0,
        protocol_binding=protocol_binding,elapsed_seconds=time.monotonic()-started))
    record=f'''# C-010：协调性可行性预试协议v1（本地预先固定）

**本轮冻结问题、四种回答、六个预定会话的24题安排、汇总规则和停线条件；没有参与者、评分、渲染或训练。已看过一个诊断例后制定，非公开预注册或正式效能检验。**

## 参与者实际判断什么

> {QUESTION}

说明：{INSTRUCTION}

四项回答为“A更协调 / B更协调 / 差不多 / 无法判断”。“差不多”是有效的无明显偏好；“无法判断”单独记原因（声音/显示、动作难辨、问题不清或其他），不能强制转换成A/B，也不能当tie或0分。选项无默认值，至少完整看完一遍才开放，最多完整播放三遍；一条合成视频共用一个音轨，保持身体/脸部和左右同步。每8题可休息。

## 六会话只为检查可用性

计划最多六次会话开始，固定P01–P06交替用F0/F1，每人24题、两表各三人，共144条计划回答；不因偏好方向或结果不显著加人，不把六人说成有效性功效设计。当前0人/0回答，未招募；作者调试与已知答案者反馈不进入预试。

F0/F1互补覆盖旧48题：每源/方法的两个锚点拆给不同表，同一人不会看到同一源/方法的两个锚点。每会话原配对左/右12/12，每方法4/4，每说话人3/3；三段各8题每源一次，连续题不重复同源，每人同一音频仍会在三方法出现三次。每原题恰被安排三次，原组件与左右方向不镜像或改动。

拆表不按输出好坏选择，使用源序号/方法索引奇偶决定原配对左右目标，再依固定SHA排序。F0锚点144123/244123为11/13，F1为13/11；这是明示的不平衡，两表等量安排后全局互补，不能声称每人锚点12/12。

这些是本地可行性预算与平衡选择，尚无任务识别力或样本量充分性的证明。

## 汇总和结果边界

主要看完成率及无法判断率Q：先算每参与者×源片的无法判断比例，再在源内等权平均参与者，最后八源等权；所有分母、缺失与技术失败单列。八源嵌套四说话人，不能把48题/144回答当独立源，或把同说话人片段当独立说话人。

探索性偏好只作描述：原配对+1、交换−1、tie0、无法判断缺失；先在方法×源×表内平均，再两表等权，最后八源等权。缺一表则该格缺失，不以0填充或悄悄删除；同时列出无法判断、tie和覆盖率，不只报告可强迫选边者的成功率。不做本预试p值、架构胜负、事后功效或训练准入结论。

本地可行性条件为：无未解决关键技术/泄漏问题；至少5/6会话完成24有效题；至少130/144计划题客观有效；Q≤20%，八源均有两表且各至少四参与者覆盖。它们是预先选择的工程决策阈值，不是文献验证的科学常数；不要求原配对获胜，也不按方法排名放行。失败说明流程/识别力仍不清楚，不能推出架构无用；通过也不证明人能检测真实协调差异或方法有效。

## 何时停止，怎样避免泄漏

文件哈希或左右组件错配、缺图/黑图/声音损坏、时长帧率起点错误、参与者看到方法/种子/答案、执行中改变显示或问题时，暂停受影响会话，保留已有记录和技术标记，修复另建版本，不静默换片或跨版本合并。普通tie/无法判断不是参与者失败；不因不利偏好或仅仅回答快而排除。

参与者包只能有问题/选项、匿名媒体ID、实际视频、匿名会话收集器；不得把整个仓库作为静态目录发布。答案、方法、种子、组件来源路径和内部allocation不进入HTML/JS、视频元数据或网络请求。仅A/B标签不足以安全盲化。当前研究者不盲；合并答案需在可行性标记规则应用后进行。

## 已有材料和实际缺口

八源音频已验证，但完整共同布局只渲染1/48；已有片仍有诊断footer，需在不改变人物面板前提下做中性文案导出。当前参与者可发布材料0，播放器/收集器及受控白名单包未实现。生成了JSON响应schema，没有任何伪造评分或空表冒充真实结果。详见[协议JSON](../../{NS}/protocol_v1.json)、[实际48题安排核验](../../{NS}/actual_manifest_allocation_audit_v1.json)。内部带答案文件只用于研究端，不能发给参与者。

下一项仅CPU：用现有这一完整视频制作一个本地技术演练包，替换诊断footer、提供同步播放与四选项/无法判断原因、先看完再开放回答；只运行开发者接线检查，导出标明DEBUG、不进入人评数据，不招募、不扩渲染或训练。

## 来源和适用范围

[Match-TTSG §4.2](https://arxiv.org/html/2310.05181)将单模态真实感与跨模态适配分开，并采用原配对/失配对照；这支持评价问题的区分，不证明我们的模型有效。本协议四项选项及可行性阈值是本地改编，不冒称复刻其五级MAS量表。

[GENEA 2023 §3–4](https://arxiv.org/html/2308.12646)也区分human-likeness与appropriateness，提供共同人物显示和配对评价先例；其跨语句换音轨不是我们同源换种子的设计，不能移植其效应量、统计测试或样本数。

[CONSORT pilot/feasibility说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC5076380/)用于提醒说明可行性目标、人数理由与推进条件；仅参考一般设计原则，不声称这个非临床预试符合临床标准或文献推荐六人。此次官方索引摘要可读，直接全文抓取受访问挑战；无引用其不可见的具体段落或条款。

E580/E583负结果保持，协调收益、可辨率、创新性仍未验证；未编辑论文正文。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(record)
    next_task='One CPU-only local developer rehearsal package using the existing completed trial: neutral footer export preserving rendered panel pixels and copied audio, single synchronized player, four options with cannot-judge reasons and complete-playback gating. Browser-check real media behavior; any debug export explicitly DEBUG, never human data. No recruitment, ratings, remaining47-trial rendering, models or training.'
    handoff=save('current_handoff_and_result_v1.json',dict(status='COORDINATION_FEASIBILITY_PROTOCOL_AND_REAL_SCHEDULE_FROZEN',
        protocol_binding=protocol_binding,allocation_audit_binding=audit,schedule_binding=schedule,response_schema_binding=schema,record_binding=bind(RECORD),
        planned_sessions=6,trials_per_session=24,planned_response_rows=144,unique_trials=48,complete_rendered_trials=1,participant_release_ready_trials=0,
        participants=0,responses=0,protocol_only=True,human_study_ready=False,external_recruitment=False,new_model_calls=0,new_updates=0,render_calls=0,
        coherence_assessed=False,perceptual_sensitivity_established=False,original_negative_screens_unchanged=True,training_ready=False,manuscript_edited=False,next_task=next_task))
    notice='> **2026-10-21 C-010协调性可行性协议冻结**：固定A/B/tie/无法判断、六会话×24题互补安排、源片等权汇总及技术停线；真实48题映射/左右平衡检查通过。0参与者/评分，材料仍仅1/48；下一只做本地单例开发者演练包，不招募或扩渲染。见[执行协议]({link})。'
    oldline='- 当前唯一下一项为CPU固定小规模配对协调性预试执行协议：问题/无法判断选项、源片级聚合、盲化与技术停线；不招募、不评分、不渲染其余47对、不调用模型或训练。'
    newline='- [x] `P1` 固定协调性可行性预试问题/四选项、六会话×24题真实互补安排、源片级描述汇总和技术停线；无参与者或评分。[协议](records/2026-10-21-c010-coordination-pretest-protocol.md)。\n- 当前唯一下一项为CPU用现有完整单例制作本地开发者演练包：中性footer、同步播放器、四选项/无法判断原因、完整播放后开放回答；浏览器实查，任何导出明确DEBUG不进入人评。不招募、不评分、不扩47对渲染或训练。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(oldline.encode())==1;raw=raw.replace(oldline.encode(),newline.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in inputs:check(b)
    save('publication_v1.json',dict(handoff_binding=handoff,record_binding=bind(RECORD),source_binding=bind(SELF),original_inputs_unchanged=True))
    print(json.dumps(dict(status='PROTOCOL_AND_ALLOCATION_FROZEN',sessions_planned=6,planned_rows=144,form_summaries=summaries,responses=0)))
if __name__=='__main__':main()
