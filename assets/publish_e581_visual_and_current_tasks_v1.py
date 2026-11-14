"""Close a completed pilot presentation and disambiguate historical task notices."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e581_saved_pilot_tradeoff_20261020'
SELF = 'assets/publish_e581_visual_and_current_tasks_v1.py'


def bind(path):
    data = (ROOT/path).read_bytes()
    return dict(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))


def save(name, obj):
    with (ROOT/NS/name).open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return bind(NS+'/'+name)


def main():
    previous = read(NS+'/current_handoff_and_result_v1.json')
    visual = read(NS+'/visualization_receipt_v1.json')
    for b in visual['artifact_bindings']+[visual['audit_binding'],visual['source_binding'],previous['summary_binding']]:
        assert bind(b['path']) == b
    assert visual['terminal_cases_plotted'] == 32 and visual['cases_retained'] == 64
    assert not visual['excluded_sources'] and not visual['excluded_seeds']
    old = (ROOT/previous['summary_binding']['path']).read_text(encoding='utf8')
    intro = ['# 当前结果的逐源片配对图', '',
        '全8条固定监控源片、两个种子全部展示。图中向左表示x0误差更低，向右表示更高；菱形是先对两个种子误差取平均再计算比值，空心圆是两个配对种子各自的比值，不是置信区间。总体行先种子后源片平均，不能将逐片百分比再平均代替。', '',
        '![全部源片的终点姿态与脸部配对比较](terminal_paired_tradeoff_v1.png)', '',
        '[可缩放SVG](terminal_paired_tradeoff_v1.svg) · [图点与输入绑定](visualization_receipt_v1.json)', '',
        '当前方案内的真实训练、64例评分及解释均已完成，当前没有已排队的GPU/训练任务。下面保留完整误差分解。此图只展示已有结果，没有产生新的实验、优化器更新或显著性结论。', '',
        '下一项尚未回答的主线问题是“表情→手势条件通路本身是否带来可重复收益”。现有x0/velocity比较没有关闭该通路，且耦合了前缀锚定语义，不能替代无表情条件或公式独立消融。该问题目前是研究缺口，尚无就绪执行器，不将它伪装成已准入的训练任务。', '',
        '---', '',]
    report = '\n'.join(intro) + old
    with (ROOT/NS/'result_summary_zh_v2.md').open('x', encoding='utf8', newline='\n') as stream:
        stream.write(report)
    summary = bind(NS+'/result_summary_zh_v2.md')
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md'):
        path = ROOT/name
        raw = path.read_bytes()
        assert (NS+'/result_summary_zh.md').encode() in raw
        path.write_bytes(raw.replace((NS+'/result_summary_zh.md').encode(),(NS+'/result_summary_zh_v2.md').encode()))
    path = ROOT/'paper-workbench/tasks.md'
    raw = path.read_bytes()
    nl = b'\r\n' if b'\r\n' in raw else b'\n'
    current = ['## 当前执行状态（覆盖下方历史进展中的旧“下一步”）', '',
        '- 当前匹配双配方pilot已结束：两臂各240步、含smoke482更新，64例完整评分；结论`PILOT_NOT_PROMISING`。E581为同一结果的CPU解释和全源配对图，不是新增实验。',
        '- 当前执行队列为空：不重启E580，不延长本次短训，不回到已停止的局部扩方向路线。以下带日期的进展提示均保留为历史记录，不是仍待执行的指令。',
        '- 主线尚缺独立的“无表情条件”对照、方向和detach消融，以及前缀处理一致的信号公式比较；当前结果只回答两种现有完整配方的开发短筛，不将其勾成整个联合FM消融已完成。', '',]
    marker = '## 当前执行状态（覆盖下方历史进展中的旧“下一步”）'.encode('utf8')
    assert marker not in raw
    cut = raw.index(nl)+len(nl)
    raw = raw[:cut]+nl+nl.join(s.encode('utf8') for s in current)+nl+raw[cut:]
    evidence = '## 证据与质量'.encode('utf8')
    done = '- [x] `P1` E580当前x0/velocity完整配方匹配短训已执行并完成64例评分；开发短筛未通过。E581已保留全源/双种子可视化与正反结果，关闭该次扩大路线。[真实结果及分解](../'+NS+'/result_summary_zh_v2.md)。'
    assert raw.count(evidence) == 1
    raw = raw.replace(evidence,evidence+nl+nl+done.encode('utf8'),1)
    old_task = '- [ ] `P1` 完成单向联合 FM 消融：无方向、无表情条件、`E_t/v_E/E_0_hat`、有无 detach、反向/双向条件和真实表情上界。'
    new_task = old_task + ' E580已完成现有x0/velocity完整配方短筛且未通过；因前缀锚定耦合，公式独立效应仍未回答。本项保持开放，不自动启动其余变体。'
    assert raw.count(old_task.encode('utf8')) == 1
    raw = raw.replace(old_task.encode('utf8'),new_task.encode('utf8'),1)
    path.write_bytes(raw)
    next_status = dict(previous)
    next_status.update(summary_binding=summary, previous_handoff_binding=bind(NS+'/current_handoff_and_result_v1.json'),
                       visualization_binding=bind(NS+'/visualization_receipt_v1.json'),
                       current_execution_queue=[], historical_notices_are_not_execution_queue=True,
                       next_research_gap='No-expression-condition and prefix-matched independent controls are still missing; no new experiment is ready or queued.',
                       current_pilot_completed=True, all_joint_FM_ablations_completed=False)
    handoff = save('current_handoff_and_result_v2.json',next_status)
    receipt = save('visual_publication_v1.json',dict(status='PUBLISHED_FULL_SOURCE_VISUAL_AND_CURRENT_TASK_STATE',
        source_binding=bind(SELF), summary_binding=summary, handoff_binding=handoff,
        visualization_binding=bind(NS+'/visualization_receipt_v1.json'),
        visual_QA='PNG inspected: all eight original source labels, two panels, individual seeds, overall ratios and captions legible; no clipped labels.',
        new_experiments=0,new_GPU_calls=0,new_training_updates=0,default_promotion=False,manuscript_edited=False))
    print(json.dumps(dict(status='PUBLISHED_E581_VISUAL_AND_CURRENT_TASKS',summary=summary,receipt=receipt),ensure_ascii=False))


if __name__ == '__main__':
    main()
