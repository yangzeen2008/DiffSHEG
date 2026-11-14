"""Publish completed annotation evidence with a current-file CAS."""
from pathlib import Path
import hashlib,json,re
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_original_emotion_annotation_CPU_20261109_v3'
C=R/'paper-workbench/C010_CURRENT.md'
EXPECTED='3f359c6187cfaf814df443a3159072fb30184a1b6c73d12e17f2fbd3ffd1dd45'
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def put(p,o):
    with p.open('x',encoding='utf-8',newline='') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)
def text(p,s):
    with p.open('xb') as f:f.write(s.replace('\r\n','\n').replace('\n','\r\n').encode('utf-8'))
def main():
    old=C.read_bytes();assert hashlib.sha256(old).hexdigest()==EXPECTED
    nextunit=dict(status='FROZEN_PAPER_ONLY_NEXT_UNIT_UNEXECUTED',name='ONE_SPEAKER_AFFECT_CONTRAST_IDENTIFIABILITY_PROOF',
        question='Can five current source means distinguish additive speaker+coarse-affect effects from speaker-affect interaction, even assuming correct labels?',
        hypothesis='Five observed speaker-affect edges provide at least one overidentifying restriction capable of rejecting an unrestricted additive model.',
        fixed_support=[['Wayne','contempt'],['Wayne','surprise'],['Scott','surprise'],['Solomon','surprise'],['Lawrence','contempt']],
        method='One symbolic design-rank proof or constructive fit for arbitrary five means;evaluate minimal missing counterfactual and content/recording confounds. No numeric arrays or simulation.',
        falsification='Exhibit an additive assignment fitting arbitrary five means to refute H;otherwise give a nonzero restriction. Seeds are not new independent sources.',
        scope='Favorable-label hypothetical only;15missing labels not certified. Finite algorithm total effects remain valid, pure emotion/identity effects unestablished.',
        resources=dict(remote_research_calls=0,arrays_models_fits_metrics=0,new_experiment_budget_issued=False),
        stopping='Complete one proof/admission verdict;no corpus search,CSV replay,new FM generation,ID swap,training,interface or parameter scans. All costs/unknowns preserved.')
    put(P/'next_speaker_affect_identifiability_proof.json',nextunit)
    report=R/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v28.md'
    body='''# C-010讨论v28：6份本地情绪记录一致，完整跨人物情绪比较仍不成立

2026-11-09，完成[v27](2026-11-09-c010-results-discussion-draft-v27.md)指定的一次原始情绪标注支持审查。**固定21个录制中只找到6份Wayne CSV；保存的6条无表头记录均通过类别文字、数字编号、起止时间和时长一致性检查，且与既有对齐录制时长相等。其余15份缺失。** 这把Wayne的文件名声明提升为有限的本地标注记录支持，没有认证全四人物的真实情绪支持，也不能认证跨人物或纯情绪因果比较。

本轮审查已经收束，不把缺失标注作为反复定位、接口开发或新增生成的理由。收益是消除这6份记录的格式和内部一致性未知；没有新增姿态、幅度、表情、协调或自然度收益。完整动作代价和旧负结果保持。

## 来源、字段和覆盖

按[冻结定位合同](../../logs/c010_original_emotion_annotation_CPU_20261109_v1/locator_scope.json)，只检查声明的四个原始目录和21个确定文件名，没有广搜备份或读取BVH/WAV/缓存数组。授权主机上的四目录均不存在；首目录listdir异常native1在CSV读取和研究worker启动前发生，[原STOP](../../logs/c010_original_emotion_annotation_CPU_20261109_v1/locator_initial_STOP.json)保留。仅继续余下三个目录及本机声明目录元数据，[定位结果](../../logs/c010_original_emotion_annotation_CPU_20261109_v1/locator_result.json)为本机6份、15份缺失。

6份源文件共170字节，本机只作不解码的原字节复制和SHA核对，语义解析全部在192.168.50.158执行。原身份校验和固定主机密钥保持。原CSV采集/导出链条未独立认证；本地存在且字节相同不等于原采集真值已认证。

第一轮冻结常见表头start/end/score、emotion或emo；实际为无表头五列。该轮安全执行native0，但把首行作为fields保留、六个status均SCHEMA_UNSUPPORTED，csv_rows原值0、known原值0。[v2原结果](../../logs/c010_original_emotion_annotation_CPU_20261109_v2/result.json)不改写成语义成功或6行。实际csv_payload_bytes_read=340，是170字节前后两次读取，不是340字节新数据。

随后先冻结[重解释合同](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/plan.json)，只在LAN读取前轮保存的JSON首行，CSV新增读取0。五列解释为class_text,start,end,duration,class_id；要求恰5列且raw_rows为空、有限数、0≤start<end、duration=end−start、整数类别0..7与文字一致。原文字00_netural作为neutral拼写变体显式保留，不改源文件。类别编号依据[v27已核验的作者说明](https://github.com/PantoMatrix/BEAT/blob/main/README.md#dataset)。

| 录制（均Wayne） | 记录类别 | 标注范围（秒） | 既有对齐时长（秒） | 本地记录判决 |
|---|---|---:|---:|---|
| 1_wayne_0_117_117 | disgust | 0–41 | 41 | 一致、覆盖 |
| 1_wayne_0_15_15 | neutral | 0–82 | 82 | 一致、覆盖 |
| 1_wayne_0_67_67 | happiness | 0–51 | 51 | 一致、覆盖 |
| 1_wayne_0_78_78 | anger | 0–46 | 46 | 一致、覆盖 |
| 1_wayne_0_88_88 | contempt | 0–77 | 77 | 一致、覆盖 |
| 1_wayne_0_99_99 | surprise | 0–55 | 55 | 一致、覆盖 |

[全部21行](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/all_21_reinterpreted_annotation_support_rows.json)保留原fields、源SHA/本机stat、声明和新解释字段。6条类别均与文件名声明一致；Scott、Solomon、Lawrence各5份缺失。未知不补作neutral。单条整段同类记录覆盖录制级时长，但没有独立帧级时间配准或逐帧人工真值认证；没有给当前60帧或384个anchor新贴硬标签，没有修改缓存。

## 可比性判决与因果适用范围

[实际结果](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/result.json)：拒绝用这组标注认证当前跨人物或情绪因果比较。已知FM标注只有Wayne88/99；已知预测检验标注只有Wayne117/15/67/78。因此Wayne子集的两类与四类声明得到本地记录一致性支持，但全21/四人物支持、整个面板的实际类别不重叠，仍不能认证。即使补齐标签，相同key或同一粗情绪也不能自动消除词句实现、韵律、姿态目标、录制和人物的混杂。

v27中Wayne88与Lawrence93的既有来源均值异号，仍是按声明类别对简单单因符号命题的有限反例；Lawrence实际标注缺失，不能升级为实际情绪已认证的总体检验。原00000/04000 seed异号继续保留。没有证明情绪无作用、ID embedding主因或交互已被测得，也没有取得新增情绪分支训练的准入证据。

## 执行、资源与退出证据

- v2真实CSV解析和v3保存JSON重解释各执行一次，native0、stop_reason=null，入口全部消费。v1定位失败、v2格式不支持和原null计数原样保留；没有覆盖STOP、claim、旧源或用户文件。
- 两次完整连续研究区间分别2.9530000000013388秒、2.9210000000020955秒，合计5.874000000003434秒，来自同一新60秒审查单元；v3独立连续上限30秒、watchdog10秒，实际全读回后退出。不借用旧I/AT、v26或旧3小时余额；本单元剩余关闭，不成为后续实验预算。
- 两次记录的准备及传输分别1.5309999999954016秒、0.9850000000005821秒，单独记账。定位后续准备0.26600000000325963秒；首个定位失败完整准备时长没有收据，保持未认证，不虚构全轮总准备时间。
- v2/v3 supervisor阶段分别0.8268762秒、0.8422238秒；角色内计时记录0.0不代表没有计算。采样树RSS峰3661824/3993600字节，role256MiB/tree512MiB、CPU线程2、GPU禁用、共享族32GiB、空闲16GiB、输出含partial1MiB/单件256KiB保持。v3共享族采样22736394816字节。
- 两轮传入源码、合同和输入字节在LAN读回SHA一致；输出逐件对照清单，原6份本机CSV不变。v3只传入前轮JSON，不再解析CSV。两轮三个远端PID+创建时间均由独立查询确认退出，本机两个controller及各自启动器亦由[独立收据](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/independent_local_controllers_exit.json)确认退出。查询者自身native0见证与研究角色分列，不递归观察。
- [v2完整字节及退出证明](../../logs/c010_original_emotion_annotation_CPU_20261109_v2/independent_byte_and_identity_proof.json)、[v3完整证明](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/independent_byte_and_identity_proof.json)保留。新增动作/音频/HuBERT数组、模型、拟合、梯度、更新、生成、物理评分和Q均0；CPU通路成功不算动作质量证据。

## 完整收益、退化和剩余未知

v5的I/AT各755完整九项训练与完整负结果保留；当前六比较均REGRESSION_STOP，17340成本/30核心没有删行。v18同例局部过幅/full欠幅、H_P_DEFICIT_ONLY=false、v23长/短时间间隔相反平均方向和3/5来源异质性、v25充分性定理/反例、v26 old优于noise且差于duplicate的四key负结果不变。v26没有获得当前FM两类支持的可迁移性认证。

主因、合格联合改进方案和实际人物/情绪交互仍未识别。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、旧IO11/observer UNKNOWN、旧32MiB和连续180秒NOT_CERTIFIED边界均保留。新清除的是6份标注格式/内部一致性未知，不是历史未知或动作质量未知。默认推理、原质量门、旧资产及Git保持。

## 唯一下一工作单元

仅完成[五来源人物×情绪对照的可识别性证明](../../logs/c010_original_emotion_annotation_CPU_20261109_v3/next_speaker_affect_identifiability_proof.json)，尚未执行。问题是：即使有利地假定声明标签全正确，现有五个来源均值是否包含可检验约束，足以区分加性人物+粗情绪模型与人物×情绪交互？固定五个观察组合，给出任意均值的构造拟合或一个非零限制，再判断最小缺失反事实及内容/录制混杂。

这是一次书面设计秩/反例分析；不读取新CSV、不拟合数值模型、不生成动作、不交换ID、不搜索语料或增建接口，不发行新实验预算。标注支线已收束，解除全四人物标注未知需独立合法原标注及时间来源证据；即便解除，也不能替代上述可识别性论证。
'''
    text(report,body)
    status='COMPLETE_PARTIAL_ORIGINAL_EMOTION_ANNOTATION_AUDIT_REJECT_CROSS_SPEAKER_CAUSAL_COMPARISON_READY_ONE_IDENTIFIABILITY_PROOF'
    summary='最新[讨论v28：真实标注部分支持与可比性判决](records/2026-11-09-c010-results-discussion-draft-v28.md)：固定21录制仅6份Wayne CSV可得，170原字节在授权LAN解析；初轮无表头格式未支持原记录保留，随后只重解释已保存JSON，6条类别文字/编号/起止/时长均一致、覆盖各自对齐录制且无文件名冲突。Scott/Solomon/Lawrence共15份缺失；全四人物实际支持及全panel类别不重叠未认证，拒绝现有跨人物/纯情绪因果比较。原导出链条/帧级时间配准未知，不贴新anchor标签。两角色native0、字节及创建身份退出通过，研究累计5.874秒/新60秒，准备传输分列，余量关闭；原定位STOP/格式不支持/raw0/null保留，0新数组/模型/拟合/质量。本轮减少6份格式与内部一致性未知，非动作改善。唯一下一为五来源人物×情绪对照的书面可识别性证明，尚未执行/无新实验预算；不再搜索缺失标注或开发标签接口，完整NO_GO及UNKNOWN保持。\n\n'
    s=old.decode('utf-8');anchor='## 当前结论\r\n\r\n';assert anchor in s
    s=s.replace(anchor,anchor+summary.replace('\n','\r\n'),1)
    marker='**当前后续状态：**';assert s.count(marker)==1
    start=s.index(marker);end=s.index('\r\n',start)
    s=s[:start]+marker+' '+status+'. Read records/2026-11-09-c010-results-discussion-draft-v28.md and logs/c010_original_emotion_annotation_CPU_20261109_v3/{final_state,result,all_21_reinterpreted_annotation_support_rows,next_speaker_affect_identifiability_proof}.json. Fixed21:6Wayne self-consistent local headerless records cover aligned durations,15missing other speakers. Original-export lineage/framewise timing NOT_INDEPENDENTLY_CERTIFIED;all21 actual affect support/full-panel disjointness not certified. REJECT current cross-speaker/pure-emotion causal interpretation;no hard60frame/anchor relabel. v1locator native1 STOP preserved;v2 native0 SCHEMA_UNSUPPORTED/rawcsv_rows0 retained;v3 native0 savedJSON review,newCSVreads0. Remote byte+PIDcreation exits and local controllers verified. New60s annotation unit consumed5.874000000003434s,closed;prep/transfer separate;no old balances. Noarrays/models/fits/physical/Q/training/default/Git changes. Next only ONE_SPEAKER_AFFECT_CONTRAST_IDENTIFIABILITY_PROOF,unexecuted paper-only favorable-label hypothetical,not label certification or new FM budget;no repeated source scans/interface chain. v5IAT755each/fullnine,original6REGRESSION_STOP17340costs30cores,H_P_DEFICIT_ONLYfalse,v23/25/26/27 evidence/all gains/regressions preserved. NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiBlimits/oldcontinuous180sNOT_CERTIFIED unchanged. Allentries consumed,noactivejob;maincause/qualifiedjointrecipe unresolved;STOPclaimsSHArawnullkept.'+s[end:]
    s=s.replace('[结果与讨论v27](records/2026-11-09-c010-results-discussion-draft-v27.md)为当前整合稿','[结果与讨论v28](records/2026-11-09-c010-results-discussion-draft-v28.md)为当前整合稿；[v27](records/2026-11-09-c010-results-discussion-draft-v27.md)保留')
    new=s.encode('utf-8');assert s.count(marker)==1
    for label,target in re.findall(r'\[([^\]]+)\]\(([^\)]+)\)',body):
        if not target.startswith('http'):assert (report.parent/target.split('#')[0]).resolve().exists(),target
    with (P/'C010_CURRENT.before.md').open('xb') as f:f.write(old)
    assert C.read_bytes()==old;C.write_bytes(new)
    inputs=[bind(R/f'logs/c010_original_emotion_annotation_CPU_20261109_v2/{n}') for n in ('plan.json','result.json','all_21_annotation_support_rows.json','independent_byte_and_identity_proof.json')]
    inputs += [bind(P/n) for n in ('plan.json','start_AUTHORIZED.json','result.json','all_21_reinterpreted_annotation_support_rows.json','native_exit.json','independent_byte_and_identity_proof.json','independent_local_controllers_exit.json','next_speaker_affect_identifiability_proof.json')]
    put(P/'final_state.json',dict(status=status,scientific_result='6 internally consistent Wayne local annotation records;15missing;reject whole-panel/cross-speaker causal comparison certification',
        uncertainty_reduced='Headerless format and class-code-duration/coverage consistency for6available records;not original-export/framewise timing certification',
        research_actual_seconds=5.874000000003434,research_unit_limit_seconds=60,research_unit_closed=True,
        new_quality_observations=0,arrays_models_fits_physical_Q=0,source_inputs=inputs,report=bind(report),current_before_sha256=EXPECTED,current_after_sha256=hashlib.sha256(new).hexdigest(),
        next='ONE_SPEAKER_AFFECT_CONTRAST_IDENTIFIABILITY_PROOF',next_unexecuted=True,new_experiment_budget_issued=False,all_entries_consumed=True,active_research_jobs=0,
        unknowns_preserved=['15annotations','original export lineage','framewise timing','naturalness','coordination','original neural final RNG flags','old IO11','old observer','old continuous180s certification'],
        v2_raw_schema_unsupported_and_csv_rows_zero_preserved=True,v1_locator_STOP_preserved=True))
    print(json.dumps(dict(status=status,current_after=hashlib.sha256(new).hexdigest(),report=str(report),all_links_valid=True),ensure_ascii=False))
if __name__=='__main__':main()
