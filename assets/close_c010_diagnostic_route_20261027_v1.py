"""Archive the accumulated current-entry history; publish one unambiguous state.

Documentation/evidence pointers only. No source/metric/model behavior changes.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require

CURRENT = ROOT/'paper-workbench/C010_CURRENT.md'
ARCHIVE = ROOT/'paper-workbench/C010_CURRENT_HISTORY_2026-10-27.md'
OUT = ROOT/'logs/c010_diagnostic_route_closeout_20261027'

TEXT = '''# C-010 当前研究状态

更新：2026-10-27。本页是唯一当前执行入口。历史过程已[原样归档](C010_CURRENT_HISTORY_2026-10-27.md)；其中旧“待启动”“E64未完成”“C64/E59”均不代表当前任务。

**当前没有通过完整质量评价的修复，也没有新候选、训练或模型队列。** C64/E64均已完成并联合质量STOP；最近两噪声对的零更新梯度观察及CPU Adam公式读数也已完成。诊断完成不等于动作修复。

用户约束继续保持：暂不追加训练，不改默认推理，不读取封存确认输出，不重复已有研究或接口检查。已消费的单次scope不复用，既有失败和评分门不改。

## 已证实的当前事实

| 证据 | 已能说明 | 解释边界 |
|---|---|---|
| [C64/E64完整固定评价](records/2026-10-27-c010-CE64-fixed-quality-recovered.md) | 两组已完成，原生最终JSON超限通过保存指标无损恢复；原联合质量STOP | 不能再以缺少E64或评分为由重跑；不证明训练充分或FM必然抖动 |
| [实际32→64动态增量](records/2026-10-27-c010-CE32to64-dynamic-alignment.md) | E新增jerk纠正范数约为自身32步左0.205%、右0.143%；1234左臂8片自身jerk/配对动态误差均增，4321的8片均降 | 不是E64相对E9的总rho；一个GT不是唯一合法动作，平均会掩盖反向作用 |
| [完整来源×种子面板](records/2026-10-27-c010-CE64-source-seed-joint-support.md) | E有6/16例双臂微改善，但0/8来源在两个既有种子下均双臂下降；16例都有原局部成本回退 | 不是普遍两臂必然冲突，也不是独立确认；同种子跨来源共享噪声 |
| [同源两起点即时场观测](records/2026-10-27-c010-E64-existing-seed-stage-contrast.md) | 跨起点的新增AC差异在小头即时输出处已经存在，不只在末端积分/交接才出现 | 跨种子隐藏状态本就不同；修正不同不等于错误，不能强求动作一致 |
| [同E64点两噪声对梯度](records/2026-10-27-c010-E64-fixed-noise-gradient-comparison.md) | 同来源、同完整ES下两原始梯度余弦0.08135，范数0.24045/0.26078；未触发裁剪，参数未更新 | 不是总体方差、Adam实际更新或动态质量证据；训练原已使用64个不同pair_seed |
| [保存Adam64的公式读数](records/2026-10-27-c010-E64-noise-Adam-readout.md) | 同一历史状态下假想65步方向余弦0.92828；原始梯度差异不能直接外推为更新近正交 | 不是实际GPU步或动作效果；仍有有限方向差，不排除长期噪声积累 |

以上均是反复使用的开放支持；训练不足、目标/表示/上下文及优化历史的独立作用尚未分开。

## 不再自动重开的路线

- 原E32/E64同片段的静态方向、DC/AC恢复、裁切、锁缝、增益或连接搜索；已有明确成本和停止结果。
- 参考历史基础场替换、W32/W544四角、旧局部多约束方向或投影；不以新的名字重新试到通过。
- 再增加这一对梯度或Adam数值摘要、清空动量、改学习率/精度、直接沿负原始梯度走一步；现有读数没有给这些动作质量依据。
- 把噪声平均当已通过机制，或挑4321作部署种子；它们没有完整联合收益证据。本轮不否定所有聚合方法，只不准直接晋级当前提案。
- 继续恢复HuBERT/语义、重跑接口/资源套件、重复原评分，或把旧缺口当作新实验；相关工作已完成。

参见[当前诊断收束决定](records/2026-10-27-c010-diagnostic-route-closeout.md)及[旧方向的去重记录](records/2026-10-26-c010-three-direction-guard-route-review.md)。

## 真正仍缺的证据

当前缺的是**一个有具体机制依据的、合法有限参数干预后的实际动态和完整代价效果**。现有噪声平均尚未成为这种候选。若要区分训练量与目标方案，还需同参数体系、因素可交代、有效部署作用足量的对照；弱效应失败不能宣称目标失配。

不因“继续推进”而自动执行Adam第65步、拼出参数候选或安排追加训练；也不以更多零更新摘要替代实际效果。新方案须先明确相对已关闭路线的新信息、预算和停止条件，再按其具体范围实施。当前没有预分配的新实验预算或scope。

## 当前运行状态

- 最近原生计算：9600真实场、2次参数VJP、2次已开放训练标签读取；0参数更新、0优化器实例、0开发标签读取。一次结束，资源已关闭。
- 后续CPU Adam读数：0新场/AD/更新/标签；CUDA未初始化，未导出候选参数或更新向量。
- 两项观测的默认执行协议均关闭，原scope已消费；无自动重试、扩展或后续队列。

原研究记录、旧数据/负结果、评分、默认模型与论文原件保持。当前状态是诊断收束与证据缺口明确，**不是修复完成**。
'''


def main():
    require(not OUT.exists() and not ARCHIVE.exists(), 'Exclusive documentation closeout, no history overwrite')
    source_paths = [ROOT/'logs/c010_E64_noise_Adam_readout_CPU_20261027/final_handoff_v1.json',
        ROOT/'logs/c010_E64_fixed_noise_gradients_single_20261026T211752Z/final_handoff_v1.json',
        ROOT/'paper-workbench/records/2026-10-27-c010-E64-noise-Adam-readout.md',
        ROOT/'paper-workbench/records/2026-10-27-c010-E64-fixed-noise-gradient-comparison.md',
        ROOT/'paper-workbench/records/2026-10-27-c010-CE32to64-dynamic-alignment.md']
    before = file_binding(CURRENT)
    raw = CURRENT.read_bytes()
    require(len(raw) == before['bytes'], 'Current entry stable before archive')
    with ARCHIVE.open('xb') as f: f.write(raw)
    archive = file_binding(ARCHIVE)
    require(archive['sha256'] == before['sha256'] and archive['bytes'] == before['bytes'], 'Byte-exact history at same relative-link root')
    require(file_binding(CURRENT) == before, 'Do not overwrite concurrent changes')
    CURRENT.write_text(TEXT, encoding='utf8')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'documentation_receipt_v1.json', dict(
        status='CURRENT_ENTRY_CONSOLIDATED_HISTORY_PRESERVED_NO_EXPERIMENT',
        previous_current_entry=before, exact_history_archive=archive,
        new_current_entry=file_binding(CURRENT), evidence_bindings=[file_binding(p) for p in source_paths],
        new_scientific_measurements=False, new_models=0, new_fields=0, new_AD=0, new_updates=0,
        new_labels=0, new_experiment_or_training_scope=False, training_authorized=False,
        original_quality_STOP_unchanged=True, diagnostic_route_closed=True, repair_complete=False,
        queued_actions=[], default_inference_changed=False))
    print('CURRENT_ENTRY_CONSOLIDATED_HISTORY_BYTE_EXACT_NO_NEW_EXPERIMENT')


if __name__ == '__main__': main()
