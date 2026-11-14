"""Publish actual failed smoke plus the bounded CPU-only bookkeeping repair."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
NS=p.NS
RUN='logs/e580_matched_recipe_pilot_20261020'
SELF='assets/publish_e580_actual_smoke_stop_v1.py'


def main():
    p.c.framework_free();out=ROOT/NS
    handoff=p.read(NS+'/current_handoff_and_readiness_v3.json')
    p.check(handoff['current_plan_binding']);p.check(handoff['current_action_card_binding'])
    actual=p.read(RUN+'/actual_outcome_v1.json');repair=p.read(NS+'/actual_smoke_stop_and_CPU_receipt_repair_v1.json')
    p.require(actual['actual_update_receipt_files']==1 and actual['phases'][0]['resources_closed'] and not (ROOT/p.RUN).exists(),'One stopped attempt, no retry')
    text='''# E580真实短训启动：第二次smoke配对检查停止；记录错误已做CPU修复

收到用户明确“开始这一次双配方短训”后，按固定v2执行计划启动了唯一一次实测。现场可用主存约12.48GiB、空闲显存10,363MiB，CPU内容/源码复核通过。实测owner耗时19.672秒，以 `STOP_INCOMPLETE_OR_UNPAIRED` 结束。

## 实际完成与未完成

真实完整模型已经初始化，保存共同初态629,272,338字节。x0配方完成1次真实smoke优化器更新，主FM loss为2144.4104、总loss2728.7793；这些单步训练loss不能代表生成质量。随后恢复共同初态，velocity配方完成首次前向，在更新前的配对检查处停止。按固定源码控制流和异常位置可推知本次2次完整网络前向、1次smoke更新；没有完成的GPU总计数回执，故不冒称独立计数器终态已读取。

正式pilot更新0次；两臂240步、64例固定输出及独立评分均未运行。保存的共同初态和原失败日志保留，不使用这次smoke继续训练，也没有终态模型可供质量比较。

原GPU worker PID6032及创建时间复核已退出，原Job空、Job与Popen原始句柄关闭，未影响其他应用。工作进程主存峰值约2.44GB；没有完成GPU峰值统计回执，不能用该主存数替代显存峰值。无自动重试。

## 已定位并修复的执行器记录错误

旧代码将 `first_pair_records[key] = record` 保存为同一个字典引用；完成x0更新后，又执行 `record.update(...)` 追加recipe、smoke、losses。velocity的新配对记录只包含原6个比较字段，旧参考却已经多了3个键，因此整字典相等检查必然失败。

CPU复核直接使用这次真实step_001回执，执行原、新AST配对分支：原代码即使输入完全相同的6字段也会失败；修复为 `dict(record)` 保存独立字典后，同样的原字段不再受后续元数据追加影响。没有替代训练回调、虚构梯度或再调用模型。由于原失败没有保存velocity的逐字段记录，仍不能排除实际运行还有其他配对差异，真实配对要由修复版实跑检查。

已生成冻结v2 GPU/CPU worker和v3当前入口，仅修复记录所有权并切换新的尝试目录；原生产模型/FM/trainer、数据、初始化、配对随机流、更新数量、评分规则及预算保持。原、新训练控制AST去除这一处记录所有权表达式及命名空间导入后完全一致。当前v3的STOP/1800秒截止各一次实际子进程检查通过，均核验退出；修复本身0新GPU调用、0更新。

## 当前下一步

修复版已CPU准备完成，实际GPU配对仍未验证。新目录为 `logs/e580_matched_recipe_pilot_retry1_20261020`，当前尚不存在。原单次任务明确不自动重试，因此这次尝试已结束；启动修复版需要一次新的明确执行选择。无需再讨论分钟数，仍按原单owner1800秒、482更新、6886预计/7000硬前向、完整评分和清理执行；新尝试从全新共同初始化开始。

[原实测终态](../e580_matched_recipe_pilot_20261020/actual_outcome_v1.json) · [原真实smoke记录](../e580_matched_recipe_pilot_20261020/step_001_v1.json) · [CPU修复证据](actual_smoke_stop_and_CPU_receipt_repair_v1.json) · [当前交接](current_handoff_and_readiness_v3.json) · [修复版动作卡](one_concrete_training_action_card_v3.json)
'''
    with (out/'actual_attempt_and_repair_summary_zh_v1.md').open('x',encoding='utf8',newline='\n') as stream:stream.write(text)
    notice='> **2026-10-20 E580真实smoke停止，CPU修复已完成**：约19.7秒内完成x0真实smoke1更新，第二配方在记录比较处停止；正式pilot0更新、未生成监控输出。字典引用误判已用真实记录复现并修复，原资源已关闭；修复版未自动重试。见[实测与修复]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=(notice.format(link=('../' if name.startswith('paper-workbench/') else '')+NS+'/actual_attempt_and_repair_summary_zh_v1.md')).encode('utf8')+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    row='| E-580-R1 | 首次真实匹配短训启动及记录修复 | 真实初态/x0单次smoke/velocity更新前检查 | 19.672秒停止；1次smoke更新、正式0更新；记录别名错误CPU修复，配对实跑未复核 | [原尝试和修复](../'+NS+'/actual_attempt_and_repair_summary_zh_v1.md) | 不构成双臂训练或生成质量比较 | 原资源闭；无自动重试，修复版待单次启动选择 |'
    p.require(b'| E-580-R1 |' not in raw,'One actual-attempt ledger row');path.write_bytes(raw.replace(b'| E-580 |',row.encode('utf8')+nl+b'| E-580 |',1))
    p.save(out,'actual_attempt_publication_v1.json',dict(status='PUBLISHED_REAL_STOP_AND_CPU_REPAIR',source_binding=p.bind(SELF),
        actual_outcome_binding=p.bind(RUN+'/actual_outcome_v1.json'),repair_binding=p.bind(NS+'/actual_smoke_stop_and_CPU_receipt_repair_v1.json'),
        summary_binding=p.bind(NS+'/actual_attempt_and_repair_summary_zh_v1.md'),actual_smoke_updates=1,actual_pilot_updates=0,retry_started=False))
    print(json.dumps(dict(status='PUBLISHED_E580_ACTUAL_SMOKE_STOP_AND_CPU_FIX',smoke_updates=1,pilot_updates=0,retry_started=False)))


if __name__=='__main__':main()
