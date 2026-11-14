"""Consolidate one saved judgment plus two technical-continuation judgments."""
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
RUNS=[OUT/'execution_v1',OUT/'execution_v2']
DEST=OUT/'complete_readback_v2'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,x):
    with (DEST/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    DEST.mkdir(exist_ok=False)
    owners=[read(p/'owner_result_v1.json') for p in RUNS]
    assert owners[0]['status']=='WORKER_TECHNICAL_STOP'
    for folder in RUNS:
        plan=read(folder/'execution_plan_v1.json')
        assert all(bind(Path(b['path']))==b for b in plan['bindings'])
    counters=[]
    for folder in RUNS:
        group=collections.defaultdict(list)
        for line in (folder/'model_calls_v1.jsonl').read_text(encoding='utf-8').splitlines():
            v=json.loads(line);group[v['kind']].append(v)
        for k,ls in group.items():assert [x['index'] for x in ls]==list(range(1,len(ls)+1))
        counters.append({k:len(ls) for k,ls in group.items()})
    counts=dict(collections.Counter(counters[0])+collections.Counter(counters[1]))
    sources=[RUNS[0]/'sync_sample_1_result_v1.json',RUNS[1]/'sync_sample_2_result_v1.json',RUNS[1]/'sync_sample_3_result_v1.json']
    rows=[]
    for path in sources:
        if not path.exists():continue
        r=read(path);a=r['scores'];assert all(math.isfinite(x) for x in a)
        i=max(range(len(a)),key=lambda i:a[i]);assert r['predicted']==r['lag_grid'][i]
        assert r['error']==r['predicted']-r['expected']
        ordered=sorted(a,reverse=True)
        assert r['top2_gap']==ordered[0]-ordered[1] and r['top_ties']==sum(x==ordered[0] for x in a)
        r['source_result']=bind(path)
        r['necessary_check']=abs(r['error'])<=5 and (r['expected']==0 or r['predicted']*r['expected']>0)
        rows.append(r)
    complete=owners[1]['status']=='COMPLETE' and len(rows)==3
    passed=complete and all(r['necessary_check'] for r in rows)
    worker=read(RUNS[1]/'worker_result_v1.json') if (RUNS[1]/'worker_result_v1.json').exists() else None
    if worker:
        assert worker['counts']==counters[1] and worker['model_state_before']==worker['model_state_after']
    # Explain precisely the filtering behavior that the continuation removed.
    omissions={}
    for sample in ['sync_sample_2','sync_sample_3']:
        f=RUNS[1]/sample/'detector_boxes_v2.jsonl'
        if f.exists():
            ds=[json.loads(l) for l in f.read_text(encoding='utf-8').splitlines()]
            assert [r['index'] for r in ds]==list(range(len(ds)))
            omissions[sample]=[r['index'] for r in ds if not r['boxes'] or int(r['boxes'][0][-1])!=0]
    base={d.metadata['Name'].lower():d.version for d in metadata.distributions() if d.metadata.get('Name')}
    assert base==read(OUT/'project_packages_before_execution_v1.json')
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    status='COMPLETE_NATIVE_NECESSARY_CHECK_PASS' if passed else ('COMPLETE_NATIVE_NECESSARY_CHECK_FAILED' if complete else 'TECHNICAL_STOP_PARTIAL')
    summary=dict(status=status,rows=rows,counts_by_attempt=counters,total_counts=counts,owners=owners,
        frame_indices_native_filter_would_omit_in_continuation=omissions,
        continuation_change='Crop all source frames with the original global detection-derived rectangle, instead of omitting frames without person in detection index0. No completed GestSync judgment repeated.',
        first_result_reused=True,extra_detector_requests=163,no_repeat_GestSync_judgments=True,
        complete=complete,native_necessary_check=passed,project_distribution_versions_unchanged=True,
        peak_cuda_allocated_v2=worker['peak_cuda_allocated'] if worker else None,
        peak_cuda_reserved_v2=worker['peak_cuda_reserved'] if worker else None,
        v1_peak_cuda_not_persisted=True,gpu_after=gpu,training_updates=0,
        independent_validation='Saved curves/argmax/errors/ties, ledger continuity, source identity, project versions; no new neural calls or physical rescoring.',
        native_frontend_timeline_fix_disclosed=True,BEAT_transfer='NOT_EVALUATED',new_repair_admitted=False,old_quality_STOP=True,queue_created=False)
    save('analysis_v2.json',summary)
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(rows),figsize=(4*len(rows),3.3),squeeze=False)
        for ax,r in zip(axes[0],rows):
            ax.plot(r['lag_grid'],r['scores'],'.-',color='#2362a0')
            ax.axvline(r['expected'],ls='--',color='#333333',label='Official label')
            ax.axvline(r['predicted'],ls=':',color='#c63d2d',label='Prediction')
            ax.set(title='%s\nlabel %d, predicted %d'%(r['id'],r['expected'],r['predicted']),xlabel='Audio offset (25 FPS frames)')
            ax.grid(alpha=.2)
        axes[0,0].set_ylabel('Native mean logit (not probability)');axes[0,-1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(DEST/'native_lag_curves_v2.png',dpi=170);fig.savefig(DEST/'native_lag_curves_v2.pdf');plt.close(fig)
    table='\n'.join('| %s | %+d | %+d | %+d | %s |'%(r['id'],r['expected'],r['predicted'],r['error'],'通过' if r['necessary_check'] else '未通过') for r in rows)
    record=ROOT/'paper-workbench/records/2026-11-02-c010-gestsync-native-complete-result.md'
    assert not record.exists()
    conclusion=('三个官方样例均通过事前必要检查，仅支持当前模型在这个固定面板上的音频—手势错位辅助观察角色。' if passed else ('原三项必要检查未通过；该固定设置收束，不调参、扩例或改网格追求通过。' if complete else '仍为技术STOP，不能以部分结果作整体科学评价，不自动继续重试。'))
    text='''# C-010：GestSync原三项的完成结果与时间轴修复

2026-11-02。接续[原生准备](2026-11-02-c010-gestsync-native-role-preparation.md)。本次隔离执行固定三例、原权重、原RGB/音频特征和错位评分公式；未训练或运行DiffSHEG。**%s**

| 样例 | 官方错位/帧 | 预测/帧 | 有符号误差/帧 | 事前必要检查 |
|---|---:|---:|---:|---|
%s

![原三例全部错位分数曲线](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/native_lag_curves_v2.png)

必要检查仍为误差不超过5帧且非零错位方向正确；不是原项目新增质量阈值。全部曲线、最高/次高差、并列数均保留，不把logit当概率或自然度。

## 实际停止和续接

初次执行在第一例完成0帧预测后，于第二例预处理后的帧数检查处停止：原163帧只剩162帧。57.141秒的原owner、失败栈和唯一已完成预测均保留，未将这次技术失败写作模型质量失败。第三例当时尚未运行。

保存视频的CPU匹配最符合原第二例第52帧被省略；单凭匹配不能认证首次检测结果。源码会把人物不处于检测索引0的帧从写入列表中删除，因而可能压缩视频时间轴。独立技术续接只将最终裁剪写入循环改成全部原始帧，裁剪框仍按原检测结果取全局范围；不放宽帧数检查，不用GT或评分调框。同时保存逐帧检测输出和编码中间件。续接检测中原过滤规则会省略的帧为`%s`，原第一次未保存检测输出的边界仍保留。

只续接第二、三例；第一例直接复用，三个GestSync判断各仅完成一次。第二例的人物检测因首次未保留原框而额外处理163帧，预算在续接前单列，没有隐藏为原总调用数。两个owner都有单次超时、内存、调用上限和Job关闭，未创建后台重试或训练队列。

## 验证与资源

GitHub/HF模型版本和权重SHA同准备记录。运行依赖隔离在日志目录；项目分发包版本清单前后相同。初始两次CPU导入缺resampy/attrs，补齐后第三次成功，均0模型。原音频仅显式设置旧STFT的return_complex=False。流式窗口适配对原函数11个窗逐值一致，模型按batch2运行，不声称与原batch12逐浮点位相同。

实际累计计数为`%s`。MediaPipe统计的是graph.process调用，未枚举内部所有神经节点；YOLO根前向含warmup。两塔与评分头分开统计，没有把三例称为三次神经前向。两次账本分别连续编号并独立读回；saved curve的argmax、误差和并列数另行核对，无新模型调用。

owner时间依次为%s秒，Job峰值RSS依次为%s GiB。v2 GPU峰值allocated/reserved为%s/%s GiB；v1异常退出前未持久化GPU峰值，不用v2值替代。v2加载后/完成后GestSync状态摘要相同；未执行优化器或参数更新。两owner关闭前剩余成员为%s，退出后GPU读数`%s`。

## 结论范围与下一步

%s 该输入路径包含明确披露的保时间轴修复，并非未经修改的原CLI复跑。三条公开样例不构成总体准确率、跨人物泛化、BEAT渲染迁移或感知质量认证。

同步关系不能决定正确动作幅度、手腕位置、姿态或高频抖动。当前结果不准入自动平移动作、同步reward、删损失或训练；原幅度/姿态/段内抖动联合门和旧STOP保持。若此角色值得继续，下一问题只能是其在固定渲染输入上的时间错位敏感性及嘴部信息隔离；当前尚未运行该迁移，不重复官方三例、调原网格或扩模型。

[原冻结计划](../../logs/c010_gestsync_native_role_20261102/execution_v1/execution_plan_v1.json) · [技术续接范围](../../logs/c010_gestsync_native_role_20261102/execution_v2/execution_plan_v1.json) · [完整独立读回](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/analysis_v2.json) · [最终交接](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/final_handoff_v2.json)。0训练、0DiffSHEG动作/标签/权重读取、0DiffSHEG新评分；默认推理与旧文件保留。
'''%(status,table,json.dumps(omissions),json.dumps(counts),
       '/'.join('%.3f'%x['elapsed_seconds'] for x in owners),'/'.join('%.3f'%(x['job_peak_rss_bytes']/(1<<30)) for x in owners),
       '%.3f'%(worker['peak_cuda_allocated']/(1<<30)) if worker else '未记录','%.3f'%(worker['peak_cuda_reserved']/(1<<30)) if worker else '未记录',
       [x['remaining_before_job_close'] for x in owners],gpu,conclusion)
    record.write_text(text,encoding='utf-8')
    for name in ['paper-workbench/C010_CURRENT.md','paper-workbench/tasks.md','paper-workbench/README.md','PAPER_WORKBENCH.md']:
        p=ROOT/name;s=p.read_text(encoding='utf-8');prefix='paper-workbench/' if name=='PAPER_WORKBENCH.md' else ''
        note='> **2026-11-02 GestSync原面板完成状态更新：** [三项预测与保帧续接](%srecords/2026-11-02-c010-gestsync-native-complete-result.md)。%s；%s。首轮第二例163→162帧技术STOP保留，续接仅修裁剪保帧并运行尚未评分两例，第一例复用；额外163帧检测单列。原三项不再待执行；同步不是幅度/姿态/抖动老师，BEAT迁移未评，0训练/DiffSHEG评分，旧STOP保持，无队列。\n\n'%(prefix,status,', '.join('%s 标注%+d/预测%+d'%(r['id'],r['expected'],r['predicted']) for r in rows))
        title,rest=s.split('\n',1);p.write_text(title+'\n\n'+note+rest.lstrip('\n'),encoding='utf-8')
    protected=read(OUT/'final_handoff_v1.json')['protected_unchanged'];assert all(bind(Path(b['path']))==b for b in protected)
    save('final_handoff_v2.json',dict(status=status,outputs=[bind(p) for p in DEST.iterdir() if p.is_file()]+[bind(record),bind(Path(__file__))],
        source_results=[bind(p) for p in sources if p.exists()],owners=[bind(p/'owner_result_v1.json') for p in RUNS],
        protected_unchanged=protected,counts=counts,training_updates=0,DiffSHEG_new_scores=0,new_repair_admitted=False,queue_created=False))
    assert all((record.parent/x).exists() for x in re.findall(r'\]\(([^)]+)\)',text) if '://' not in x)
    print(json.dumps(dict(status=status,rows=[dict(id=r['id'],expected=r['expected'],predicted=r['predicted'],error=r['error']) for r in rows],counts=counts),ensure_ascii=False))

if __name__=='__main__':main()
