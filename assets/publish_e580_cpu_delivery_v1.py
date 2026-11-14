"""Publish operational handoff only; preserve all frozen sources and prior receipts."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as current
p=current.p
SELF='assets/publish_e580_cpu_delivery_v1.py'


def main():
    p.c.framework_free();out=ROOT/p.NS;handoff=p.read(p.NS+'/current_handoff_and_readiness_v2.json')
    for binding in (handoff['current_plan_binding'],handoff['current_action_card_binding']):p.check(binding)
    plan=p.read(handoff['current_plan_binding']['path'])
    for binding in plan['input_bindings']:p.check(binding)
    p.require(not (ROOT/p.RUN).exists(),'No actual model/training namespace created')
    report='''# E580：真实选定数据和双配方执行入口已完成 CPU 准备

本轮补齐 E579 所缺的416条真实记录导出，以及一份调用原生产方法的配对 pilot 执行器。实际模型调用、GPU调用和优化器更新均为0；未写论文正文。当前入口为 v2，v1 保留作历史审计。

## 已经真实完成

- 从开放 fit 源片原训练缓存读取384条训练记录和32条监控记录，连同四个原统计量，导出三个独立数据包；合计75,663,362字节（约75.7MB）。
- motion、Mel、HuBERT、speaker和sem逐条与真实 `BeatDataset.__getitem__` 方法结果核对一致；时间重叠逐帧一致，原LMDB身份未变。未读val/test或保留源片标签/输出，未声称全9.77GB缓存已整体哈希。
- 导出实际owner耗时约5.17秒、worker峰值主存约553MiB；导出进程与原始句柄关闭。训练、生成条件、评分标签三个包相互分离，生成包不含GT。
- 当前 v2 入口默认只做标准库CPU校验：全部银行内容SHA、数组头/形状/类型、配置差异、固定240步顺序、15个原trainer方法的精确AST依赖闭包。原模型、FM和trainer生产源码未改。
- 当前单owner1800秒STOP/截止条件各经过一次真实子进程验收，均由worker识别并退出，原Job/Popen句柄关闭，PID及创建时间退出复查通过。截止验收使用同一生产时钟函数和1800秒描述符，令真实起点位于1799秒前，不假等30分钟，也未替换时钟。此前v1及导出器验收保留。

## 执行器具体做什么

真实执行分支将创建一个全新共同初始化状态，两个配方先各做一次丢弃的真实smoke，恢复完整参数/缓冲区后各训练240步；使用真实 `forward/backward_G/update`、Adam和原0.5梯度裁剪，无模拟训练回调。每步比较原样本、随机流、噪声/时间/前缀哈希。只导出共同初态及两个终态模型状态，不保留可续训优化器检查点。

两臂均在0/240步、两种子、8片监控源上调用真实RK4/50生成，保留全部64例。独立CPU评分先确认GPU进程已退出，再核验13数组自历史拼接、每例173指标及5985物理量，用SciPy复核SO3主指标和原量纲脸部RMSE。全部逐例负向差异均保留；不套用旧案例保护阈值，也不改写旧失败。

这里只比较现有x0与velocity完整条件配方（包括已知表情前缀锚定差异）；不能解释为干净估计公式的独立因果收益。24训练/8监控源均已用于开发，监控源与本次训练源不重叠，但不是未见测试集。

## 当前准备结论及剩余边界

数据和执行源码已通过CPU准备验收；真实模型导入/初始化、显存峰值、真实smoke/训练及新输出评分尚未运行，不能把静态检查写成训练通过或质量改善。当前未查询、未认证现场资源。行政路径被共同重定位到新namespace，原FM统计接口从bank注入，避免重新打开旧统计/检查点路径。

下一项实际动作已经具体固定：一次匹配配方短训，含资源准入、smoke、双臂训练、全部终点评分和清理。上限仍为单owner1800秒、482总更新、6886预计/7000硬前向、3GiB导出；启动需可用主存10GiB、空闲显存9GiB，worker RSS8GiB、GPU allocated/reserved6/8GiB上限。启动复核/哈希/IO均计入原owner，不重置时钟，不自动重试或追加批次。

本次授权只覆盖CPU准备，因此没有生成或伪造“人类明确开始训练”的动作回执，也没有自动启动。通用“继续推进”心跳应复用已完成交付，不再排重复CPU准备或诊断链；真正的下一步是明确开始这一次配对短训。用户已有不限时长授权，无需再次询问分钟数。

当前可直接复查：`.venv/Scripts/python.exe -B -X utf8 assets/run_e580_matched_recipe_pilot_v2.py --validate-only`。该默认入口不会加载模型或调用GPU。

[当前交接与边界](current_handoff_and_readiness_v2.json) · [一次具体训练动作卡](one_concrete_training_action_card_v2.json) · [当前执行计划](paired_pilot_launch_plan_v2.json) · [真实数据导出清单](selected_bank_export_manifest_v1.json) · [CPU结构验收](CPU_driver_validation_v2.json)
'''
    with (out/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write(report)
    notice='> **2026-10-20 E580真实数据/配对driver CPU准备完成**：416真实记录导出75.7MB并与原Dataset一致；双配方原训练方法、独立64例评分及当前1800秒跨进程STOP/截止已验收。实际0模型/GPU/更新，真实初始化与训练未测；下一具体动作为一次明确开始的匹配短训，通用心跳不重复排准备。见[当前交付]({link})。'
    docs=('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md')
    for name in docs:
        path=ROOT/name;raw=path.read_bytes();linebreak=b'\r\n' if b'\r\n' in raw else b'\n'
        link=('../' if name.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        text=notice.format(link=link).encode('utf8')+linebreak+linebreak
        if name=='PROGRESS.md':updated=text+raw
        else:
            cut=raw.index(linebreak)+len(linebreak);updated=raw[:cut]+linebreak+text+raw[cut:]
        p.require(b'E580'+ '真实数据/配对driver'.encode('utf8') not in raw,'One current operational notice')
        path.write_bytes(updated)
    ledger=ROOT/'paper-workbench/experiments.md';raw=ledger.read_bytes();linebreak=b'\r\n' if b'\r\n' in raw else b'\n'
    row='| E-580 | 双配方pilot真实bank与driver准备 | 416真实记录/原训练AST闭包/64例独立评分/当前1800秒STOP及截止 | 数据原方法一致75.7MB；源码/数据CPU验收通过，实际0GPU/更新，模型运行未测 | [当前交付](../'+p.NS+'/result_summary_zh.md) | 工程准备非质量收益；完整配方对照非独立公式因果 | CPU完成；下一明确开始一次匹配短训，心跳不重复诊断 |'
    p.require(b'| E-580 |' not in raw,'One E580 ledger row');ledger.write_bytes(raw.replace(b'| E-579 |',row.encode('utf8')+linebreak+b'| E-579 |',1))
    p.save(out,'operational_publication_v1.json',dict(status='PUBLISHED_CPU_PREPARATION_ONLY',report_binding=p.bind(p.NS+'/result_summary_zh.md'),
        source_binding=p.bind(SELF),current_plan_binding=handoff['current_plan_binding'],new_GPU_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PUBLISHED_E580_CPU_HANDOFF',training_started=False)))


if __name__=='__main__':main()
