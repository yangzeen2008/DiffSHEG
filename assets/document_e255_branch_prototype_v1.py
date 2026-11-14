# -*- coding: utf-8 -*-
"""Document a real source-derived prototype, distinguishing replay from speedup."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e255_branch_prototype_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-expression50-gesture25-prototype.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    c=json.loads((OUT/'actual_cpu_v1.json').read_bytes());a=json.loads((OUT/'actual_gpu_v1.json').read_bytes());q=json.loads((OUT/'prototype_quality_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes())
    assert c['status']=='PASS_BRANCH_PROTOTYPE_CPU' and a['status']=='PASS_BRANCH_PROTOTYPE_GPU'
    g=a['results'][0];cpu=c['results'][0];rows={(x['clip'],x['method']):x for x in q['case_rows']}
    brief='分支采样原型已实现：完整50/50路径逐位回放原求解器；表情50/姿态25候选保留四片完整表情输出，姿态分支200→100次。仅单窗验证，独立成本与自身历史链尚未测；默认50/训练NO_GO。'
    stats=''
    for clip in p['clips']:
        ref,can=rows[(clip,'reference')],rows[(clip,'candidate')]
        stats+=f"| {clip} | {ref['arm_RMS_deg']:.8f} | {can['arm_RMS_deg']:.8f} | {can['arm_RMS_deg']-ref['arm_RMS_deg']:+.8f} | {ref['mouth_RMSE']:.8f} |\n"
    body=f'''# 表情50步、姿态25步：真实分支采样原型与等价回放

日期：2026-10-13；E-255；D-208；R-2026-10-13-097。

{brief}

## 从模态诊断推进到方法原型

E254已实测表情历史不受姿态历史反向影响，并可经既有条件路径影响姿态。本轮实现[分支采样原型](../../assets/directed_branch_rk4_prototype_v1.py)，尝试在保留高精度表情积分时减少姿态分支计算。没有修改原模型、权重、FlowMatching源码或默认推理。

原型从冻结UniDiffuser._forward_impl的实际AST提取表达分支前半段及原姿态encoder调用，调用原E9权重的encoder_aud、encoder_exp、encoder_ges；共享模式标志按原源码进入并在finally恢复。不是随机/合成输出或替代模型。重放参考为实际原FlowMatching.sample_with_inpaint。

## RK4状态契约

同一时间的k2与k3输入状态通常不同，因此不能按时间去重表情结果。原型逐阶段保存表情速度、表情条件和音频条件，完整保留50步×4=200个实际阶段。

姿态同为50步时，按对应原k1/k2/k3/k4表情阶段重放姿态，得到全张量逐位相同结果。姿态降为25步时，一个姿态步跨两个表情细步，其阶段使用细网格起点、中间节点、中间节点、终点的实际表情状态与速度。原k4不是加权RK4终点，故另外求一次最终表情端点速度，表情/音频调用均为201，不能写成200。

粗姿态中点明确吸附到其间的float32表情节点；最大偏离算术粗中点为{g['coarse_timing']['max_midpoint_snap_delta']:.17g}。这是候选的显式数值定义，不冒称它等同于原联合RK4/25，亦未用小容差代替全50步逐位核对。两条积分路径保留同一已生成20帧硬前缀和同一随机噪声；关闭原平滑、释放blend、速度修复。

## 真实CPU与GPU等价验证

CPU使用原E9完整权重、Solomon batch1、34帧，50步时间网格的前两个步作有限阶段核对；原源码仅将循环限制为前两步，未把这个部分轨迹当作完整样本或质量结果。原型逐位重现参考，CUDA未初始化。实际joint/audio/expression/gesture计数为8/17/17/20；合计54次子模块调用（joint计数单列，不重复加进子模块总数）。CPU整体{c['outer_elapsed_seconds']:.3f}秒、树RSS峰值{c['peak_tree_rss_bytes']}字节。

CPU通过后才执行GPU单窗：window7、seed144130、原bank batch4、同一已保存50步自身历史，先逐位重现原E251的整个RK4/50窗口；然后等网格分支重放的4×34×192全部输出逐位相同；最后生成表情50/姿态25候选。候选四片×34帧×51表情维度逐位等于原50步输出，20帧硬前缀也逐位保留。作者再以stdlib解析NPY原字节复核全张量和表情列，避免浮点显示或四舍五入造成假相等。

GPU整体{a['outer_elapsed_seconds']:.3f}秒，三项参考/重放/候选计算合计{g['execution_seconds']:.7f}秒；树RSS峰值{a['peak_tree_rss_bytes']}字节，CUDA allocated峰值{g['whole_worker_cuda_peaks']['allocated']}字节。保持CPU owner120/worker90/watchdog100、GPU owner180/worker60/watchdog75、cleanup2秒，以及4GiB树RSS/2GiB CUDA/8MiB raw+1MiB reserve。两次原Popen物理关闭与空Job/checked close通过。

## 调用量与当前不能确认的成本

GPU实际pre_hook计数为joint200、audio401、expression401、gesture500，共1302次音频/表情/姿态子模块调用。它包括原联合50步、单次表情缓存构建（201次表情/音频）以及两次姿态重放（200+100），且两个原型路径共用该缓存。

独立候选每窗按实现为audio201、expression201、gesture100，对照原50步各200；姿态调用减半，表情/音频各增加一次终点评估。子模块代价不同，缓存也有时间与内存成本，不能由调用量直接宣称16.5%或两倍速度。本轮没有单独冷进程计时完整候选，也未把共享缓存后的候选耗时作为加速证据。

## 单窗自由提交帧质量

只在生成结束后的CPU评分读取GT，对提交[20:30]、原片GT[90:100]计算原SO3手臂RMS与原系数嘴/颌RMSE。硬前缀和lookahead不计入质量；保留四片，未选择一个有利单例代替总体。

| 片段 | 原50步手臂RMS° | 候选手臂RMS° | 绝对变化° | 嘴/颌RMSE，两者完全相同 |
|---|---:|---:|---:|---:|
{stats}
姿态误差有小幅增减，Lawrence略增；没有制定非劣门限，不宣称姿态无损。当前使用已保存50步历史，尚未运行候选自身历史链，也不能从单窗表情逐位一致宣称整链质量通过。唯一GT与窗口帧不当作独立样本。

## 下一项与论文用途

下一项冻结两个新进程的完整自身历史对照：原RK4/50与该分支候选各生成四片、seed144123、16窗、180提交帧。每窗都重新构建自己的表情缓存，候选使用自己的上一窗历史；不得跨两算法共享缓存。先核对原50步整链回放，再量完整链采样及端到端耗时、真实分支计数、缓存峰值，以及姿态/表情逐片质量。当前只是设计，未运行。

这使论文的方向性条件路径有了可执行的推理预算候选，下一次实验可以直接回答“保住表情历史是否能避免25步表情退化，且总成本是否下降”。本轮证明实现的回放与单窗表情保持，没有证明速度收益、完整历史稳定性、整体优越性或新颖性；正式正文未改。

全部参数/buffer原encoder SHA前后不变，requires_grad=false、grad=None、更新0。1759份旧原件raw SHA/id5保持。作者自检，independent_review=false；quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET、完整梯度科学完成0/2、训练NO_GO、默认RK4/50。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[真实CPU结果](../../{NS}/actual_cpu_v1.json)、[真实GPU结果](../../{NS}/actual_gpu_v1.json)、[单窗质量](../../{NS}/prototype_quality_v1.json)、[原字节/资源作者复核](../../{NS}/actual_self_review_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E255真实分支原型**：'+brief+'见[R097](records/2026-10-13-expression50-gesture25-prototype.md)。\n\n- [x] P1 实现真实表情阶段缓存与粗姿态RK4原型；CPU有限阶段及GPU完整50步逐位回放，单窗候选表情保持；原资源关闭通过，未宣称完整链或加速准入。')
    table('paper-workbench/experiments.md','| E-255 | 表情50/姿态25真实分支原型 | CPU真实有限阶段，GPU batch4完整50回放及候选；原权重/历史/随机流 | 50/50逐位等价，候选四片表情逐位保持；姿态200→100次、表情/音频201次；单窗手臂小幅增减 | [R097](records/2026-10-13-expression50-gesture25-prototype.md)、[quality](../'+NS+'/prototype_quality_v1.json) | 原型回放与单窗描述；非独立计时/非整链/非新颖性证明 | 实现与局部验证完整；下一项完整自身历史公平成本/质量；默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-097 | 2026-10-13 | [表情50/姿态25分支采样原型](2026-10-13-expression50-gesture25-prototype.md) | E-255；D-208 | 真实原型/全50回放、单窗表情逐位保持；成本/完整链尚未准入，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-208：以完整自身历史与独立成本评价分支候选\n\n'+brief+' 保留每个RK4实际阶段与额外终点表达评估；粗中点时间吸附明示，不用调用数代替速度。下一项原50与候选各在新进程中生成自身历史，不共享缓存，不用50历史当免费条件；先核对基线整链再评公平成本与逐片质量。见[R097](records/2026-10-13-expression50-gesture25-prototype.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E255真实分支原型**：'+brief+'见[当前记录]('+RECORD+')。')
    spec=importlib.util.spec_from_file_location('e255_runner',ROOT/'assets/probe_e255_branch_prototype_v1.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    design=dict(status='PROPOSED_NOT_EXECUTABLE_OWN_HISTORY_BRANCH_COST_QUALITY',variants=['original_joint_RK4_50','expression50_gesture25'],fresh_process_each=True,seed=144123,batch_size=4,windows=16,committed_frames=180,shape=[4,34,192],
        history='each variant own previous generated20, no GT or cross-variant history',cache='build and release per candidate window; no shared cache between variants',reference_all_windows_bitwise_required=True,
        expected_counts=dict(reference=dict(joint=3200,audio=3200,expression=3200,gesture=3200),candidate=dict(joint=0,audio=3216,expression=3216,gesture=1600)),
        metrics=['synchronized sampler total including cache build and actual observers','chain and end-to-end wall','actual head counters and cache/CUDA/RSS peaks','complete180/cold30/continuation150 pose and face per clip and aggregate'],
        execution_ready=False,authority_issued=False,optimizer_updates=0,formal_margin='NOT_SET',training_admission='NO_GO')
    runtime.save('next_own_history_design_v1.json',design)
    print(json.dumps(dict(status='DOCUMENTED_E255_REAL_BRANCH_PROTOTYPE',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e255_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    else:raise ValueError('Explicit documentation or workbench mode required')
