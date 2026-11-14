"""Read completed native receipts/curves; no neural execution or score recompute."""
import collections
import hashlib
import json
import math
import re
import subprocess
from importlib import metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_gestsync_native_role_20261102'
RUN=OUT/'execution_v1'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(name,obj):
    with (RUN/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    owner=read(RUN/'owner_result_v1.json')
    plan=read(RUN/'execution_plan_v1.json')
    assert all(bind(Path(b['path']))==b for b in plan['bindings'])
    ledger=[json.loads(l) for l in (RUN/'model_calls_v1.jsonl').read_text(encoding='utf-8').splitlines()]
    grouped=collections.defaultdict(list)
    for row in ledger:grouped[row['kind']].append(row)
    for kind,rows in grouped.items():assert [r['index'] for r in rows]==list(range(1,len(rows)+1))
    counts={k:len(v) for k,v in grouped.items()}
    complete=(RUN/'worker_result_v1.json').exists() and owner['status']=='COMPLETE'
    result=read(RUN/'worker_result_v1.json') if complete else None
    rows=[]
    for name in ['sync_sample_1','sync_sample_2','sync_sample_3']:
        p=RUN/(name+'_result_v1.json')
        if not p.exists():continue
        row=read(p);curve=row['scores'];grid=row['lag_grid']
        assert len(curve)==len(grid) and all(math.isfinite(x) for x in curve)
        expected_index=max(range(len(curve)),key=lambda i:curve[i])
        assert row['predicted']==grid[expected_index]
        assert row['error']==row['predicted']-row['expected']
        ordered=sorted(curve,reverse=True)
        assert row['top2_gap']==ordered[0]-ordered[1]
        assert row['top_ties']==sum(x==ordered[0] for x in curve)
        row['necessary_row_check']=abs(row['error'])<=5 and (row['expected']==0 or row['predicted']*row['expected']>0)
        rows.append(row)
    passed=complete and len(rows)==3 and all(r['necessary_row_check'] for r in rows)
    if complete:
        assert result['counts']==counts and result['native_necessary_check']==passed
        assert result['model_state_before']==result['model_state_after']
    base={d.metadata['Name'].lower():d.version for d in metadata.distributions() if d.metadata.get('Name')}
    assert base==read(OUT/'project_packages_before_execution_v1.json')
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    analysis=dict(status='COMPLETE_NATIVE_CHECK_PASS' if passed else ('COMPLETE_NATIVE_CHECK_FAILED' if complete else 'TECHNICAL_STOP_PARTIAL_NOT_QUALITY_RESULT'),
        rows=rows,complete=complete,native_necessary_check=passed,counts=counts,
        owner=owner,peak_cuda_allocated=result['peak_cuda_allocated'] if result else None,
        peak_cuda_reserved=result['peak_cuda_reserved'] if result else None,
        independent_checks='Saved curve argmax, error, ties, top2 gaps, call continuity, source hashes and package versions; no neural or physical rescore.',
        project_distribution_versions_unchanged=True,gpu_after=gpu,
        limitation='Only three official native clips and fixed necessary check; no population accuracy, BEAT transfer, amplitude/pose/jitter or repair claim.',
        training_updates=0,old_quality_STOP=True,new_repair_admitted=False,queue_created=False)
    save('independent_result_readback_v1.json',analysis)
    if complete:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,3.3))
        for ax,row in zip(axes,rows):
            ax.plot(row['lag_grid'],row['scores'],marker='.',color='#2563a5')
            ax.axvline(row['expected'],ls='--',color='#333333',label='Official label')
            ax.axvline(row['predicted'],ls=':',color='#cf3c32',label='Prediction')
            ax.set_title('%s\nlabel %d, predicted %d'%(row['id'],row['expected'],row['predicted']))
            ax.set_xlabel('Audio offset (frames at 25 FPS)');ax.grid(alpha=.2)
        axes[0].set_ylabel('Native mean logit (not probability)')
        axes[-1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(RUN/'native_lag_curves_v1.png',dpi=170);fig.savefig(RUN/'native_lag_curves_v1.pdf');plt.close(fig)
    table='\n'.join('| %s | %+d | %+d | %+d | %s |'%(r['id'],r['expected'],r['predicted'],r['error'],'通过' if r['necessary_row_check'] else '未通过') for r in rows)
    record=ROOT/'paper-workbench/records/2026-11-02-c010-gestsync-native-result.md'
    assert not record.exists()
    timing=result['elapsed_seconds'] if result else owner['elapsed_seconds']
    record.write_text('''# C-010：GestSync原三项同步验证结果

2026-11-02。接续[独立同步角色准备](2026-11-02-c010-gestsync-native-role-preparation.md)，固定原官方三例、原模型/音频参数、50帧聚合及5帧错位网格执行。**没有训练、DiffSHEG采样、旧动作/标签读取或真实动画质量评分。**

## 实际结果

状态：`%s`。%s

| 官方样例 | 标注错位/帧 | 预测错位/帧 | 有符号误差/帧 | 事前必要检查 |
|---|---:|---:|---:|---|
%s

完整原始曲线、最高/次高差、最高并列数保存在[独立结果读回](../../logs/c010_gestsync_native_role_20261102/execution_v1/independent_result_readback_v1.json)，没有只留最优项、改变聚合长度、偏移网格、分辨率或重新选择样例。全曲线argmax与误差由标准库另行读回，不增加前向。

%s

## 输入、兼容调整与实际调用

使用此前固定的GitHub `36a4759734ba592bcee3f6756f149817f21a9bb8`及作者HF `b118beb20fafb835ca62549dba9184cd7fa3d92a`。338009918字节RGB权重官方LFS SHA再次一致，严格加载state_dict；未把它替换为JEGAL。人物检测采用官方入口要求的YOLOv9c，其51794840字节来自Ultralytics固定发布链接；发布API未提供独立digest，本地SHA用于后续绑定，不冒称有独立官方SHA认证。

隔离依赖位于原日志目录runtime_deps，项目分发包版本清单前后相同。CPU导入先因resampy、后因attrs缺失停止，两个记录保留，补齐后第三次CPU导入成功；这些导入阶段均无模型构造或前向。

沿官方人物裁剪、可见性判断及MediaPipe脸部遮罩，并逐例检查CFR帧数；未保持时即技术STOP。本次第二例从163变为162帧，触发了该检查，尚未对第二例评分。新分批适配器在CPU对原函数11个窗逐值核对通过。双塔按原25帧窗口顺序、batch2执行，避免一次物化全部重叠窗；不声称与原batch12逐浮点位相同。旧音频STFT只显式增加return_complex=False；使用librosa0.9.2和原特征参数，未换音频定义。

实际计数：`%s`。计数区分YOLO请求、其根模型前向、MediaPipe图process、RGB塔、音频塔及评分线性头；MediaPipe内部各神经节点没有逐个计数，不能把图process数当所有内部前向总数。所有事件按种类连续编号保存于[调用账本](../../logs/c010_gestsync_native_role_20261102/execution_v1/model_calls_v1.jsonl)。没有把一次完整面板称为一次神经前向。

worker约%.3f秒；owner约%.3f秒，Job峰值RSS %.3f GiB。GPU allocator峰值allocated/reserved为%s/%s GiB。owner已退出，关闭Job前剩余成员为%s；GPU退出后读数：`%s`。这是本任务进程关闭证据，不声称清空其它用户进程。

## 结论与下一步边界

%s

同步任务回答相对时间错位，不回答应有手腕位置、活动幅度、局部抖动或姿态。一个argmax总会给出候选点，原始曲线仍须随结果保留。三例不构成总体准确率、跨说话人泛化或渲染迁移认证。原幅度/姿态/抖动联合门及历史STOP全部保持，不晋级新修复、损失或训练。

[冻结执行计划](../../logs/c010_gestsync_native_role_20261102/execution_v1/execution_plan_v1.json) · [CPU流式适配与事前网格](../../logs/c010_gestsync_native_role_20261102/execution_v1/cpu_review_v1.json) · [owner回执](../../logs/c010_gestsync_native_role_20261102/execution_v1/owner_result_v1.json) · [最终交接](../../logs/c010_gestsync_native_role_20261102/execution_v1/final_handoff_v1.json)。没有自动重试或后续模型/训练队列。
'''%(analysis['status'],
      '原三项面板完整结束。' if complete else '技术停止；仅报告已留下的部分结果，不给整体质量结论。',
      table or '| 尚无完整预测 | — | — | — | 未评价 |',
      '![三条原生错位分数曲线](../../logs/c010_gestsync_native_role_20261102/execution_v1/native_lag_curves_v1.png)' if complete else '',
      json.dumps(counts,ensure_ascii=False),timing,owner['elapsed_seconds'],owner['job_peak_rss_bytes']/(1<<30),
      '%.3f'%(result['peak_cuda_allocated']/(1<<30)) if result else '未记录',
      '%.3f'%(result['peak_cuda_reserved']/(1<<30)) if result else '未记录',owner['remaining_before_job_close'],gpu,
      '本设置通过事前原生同步必要检查，仅获得这一窄角色的辅助观察资格。DiffSHEG渲染迁移仍未评价；不得直接移动动画、按同步分数优化动作或追加训练。' if passed else ('原生同步必要检查未通过，这个固定设置收束。不扩样例、改步长/聚合/遮罩追求通过，也不把失败归为所有同步模型无效。' if complete else '保留技术失败，不将其当科学否证；本轮不自动重试或修改固定科学面板。')),
      encoding='utf-8')
    phrase='原生必要检查通过' if passed else ('原生必要检查未通过' if complete else '技术STOP、原生未完整评价')
    for name in ['paper-workbench/C010_CURRENT.md','paper-workbench/tasks.md','paper-workbench/README.md','PAPER_WORKBENCH.md']:
        p=ROOT/name;text=p.read_text(encoding='utf-8');prefix='paper-workbench/' if name=='PAPER_WORKBENCH.md' else ''
        note='> **2026-11-02 GestSync原三项验证结束：** [完整曲线与实际调用]('+prefix+'records/2026-11-02-c010-gestsync-native-result.md)。'+phrase+'；'+', '.join('%s 标注%+d/预测%+d'%(r['id'],r['expected'],r['predicted']) for r in rows)+'。不调参或自动重试；仅限音频—手势时间错位，不作幅度/姿态/抖动老师或修复晋级。隔离环境、进程关闭，0训练/DiffSHEG新评分；此前待原三项已由本次执行消费，无后台队列。\n\n'
        first,rest=text.split('\n',1);p.write_text(first+'\n\n'+note+rest.lstrip('\n'),encoding='utf-8')
    protected=read(OUT/'final_handoff_v1.json')['protected_unchanged']
    assert all(bind(Path(b['path']))==b for b in protected)
    save('final_handoff_v1.json',dict(status=analysis['status'],analysis=bind(RUN/'independent_result_readback_v1.json'),
        record=bind(record),actor=bind(ROOT/'assets/run_c010_gestsync_native_v1.py'),finalizer=bind(Path(__file__)),
        outputs=[bind(p) for p in RUN.glob('*') if p.is_file()],protected_unchanged=protected,
        project_distribution_versions_unchanged=True,training_updates=0,new_DiffSHEG_scores=0,new_repair_admitted=False,queue_created=False))
    assert all((record.parent/x).exists() for x in re.findall(r'\]\(([^)]+)\)',record.read_text(encoding='utf-8')) if '://' not in x)
    print(json.dumps(dict(status=analysis['status'],rows=[dict(id=r['id'],expected=r['expected'],predicted=r['predicted'],error=r['error']) for r in rows],counts=counts),ensure_ascii=False))

if __name__=='__main__':main()
