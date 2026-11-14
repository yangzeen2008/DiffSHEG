# -*- coding: utf-8 -*-
"""Publish the concrete saved-trajectory gradient localization and next cut."""
from pathlib import Path
import base64,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e266_saved_endpoint_vjps_20261013'
RECORD='paper-workbench/records/2026-10-13-saved-trajectory-endpoint-gradient-isolation.md'


def bind(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    path=ROOT/NS/name;assert not path.exists()
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def insert(path,text,table=False):
    target=ROOT/path;lines=target.read_text(encoding='utf8').splitlines(True)
    index=next(i+1 for i,line in enumerate(lines) if line.startswith('|---')) if table else 1
    lines.insert(index,text if table else '\n'+text+'\n');target.write_bytes(''.join(lines).encode('utf8'))


def document():
    a=json.loads((ROOT/NS/'actual_outcome_v1.json').read_bytes())
    r=json.loads((ROOT/NS/'author_review_v1.json').read_bytes())
    bridge=json.loads((ROOT/NS/'training_branch_bridge_v1.json').read_bytes())
    assert a['status']=='COMPLETE_CPU_GPU_ENDPOINT_VJP_ISOLATION' and [x['over_tolerance'] for x in r['reviews']]==[0,1]
    failed=r['reviews'][1]['failures'][0]
    p=json.loads((ROOT/NS/'protocol_v1.json').read_bytes())
    save('next_shared_operator_cut_design_v1.json',dict(status='PROPOSED_SAME_SAVED_TRAJECTORY_SHARED_OPERATOR_CUTS',
        parent_binding=bind(NS+'/author_review_v1.json'),original_case=p['case'],materials=[x['binding'] for x in p['materials']],
        source_bindings=[bind(x) for x in ('utils/rollout_objectives.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')],
        selected_cuts=['physical rotation matrices and raw face coefficients','rotation matrices plus first-order local angular velocity and raw face coefficients'],
        use_real_production_helpers=['_physical','_temporal','_rotation_log','_groups','_summarize','rollout_support'],
        checks=['Bind the same archived prediction/GT/normalization; all60 frames/47 joints/51 face channels remain.',
            'At each graph boundary detach only that actual intermediate into a leaf; evaluate all8 original endpoint formulas with the same support/reduction.',
            'Require identical8 scalar losses to this localGPU observation before comparing boundary gradients.',
            'Compare joint weighted leaf VJP with eight leaf VJPs followed by original fixed-order CPU float32 alpha-add; export complete raw boundary gradients.',
            'Keep original1e-6/1e-4 values as descriptive boundary tolerances; do not change original parameter gate.',
            'Report whether failures already occur downstream of physical AA conversion or local angular-log; do not infer a specific kernel from a numerical difference.'],
        posthoc_diagnostic=True,no_parameter_or_lambda_selection=True,proposed_worker_seconds=60,proposed_owner_seconds=180,
        proposed_RSS_bytes=2<<30,proposed_CUDA_allocator_bytes=512<<20,proposed_export_bytes=8<<20,
        model_calls=0,new_parameter_VJPs=0,checkpoint_deserialization=False,optimizer_updates=0,
        runtime_implementation_ready=False,execution_ready=False,new_model_run_authorized_by_this_design=False,
        old_full_RK4_gradient_gates_complete='0/2 unchanged',training_authorized=False,training_admission='NO_GO',quality='NOT_EVALUATED'))
    brief='旧联合门失败范围已锁定weighted rollout：原CFM/输出/标量/B1/state通过。真实归档轨迹终点反向隔离：CPU11520坐标超原容差0，GPU1（frame23/LArm1/x）；原始叶梯度全量复算。差异已在网络参数反向之前出现，不能解释全部旧154961参数失败；原门不改、训练NO_GO。'
    rows=[]
    for device in r['reviews']:
        rows.append(f"| {device['device']} | {device['coordinates']} | {device['bitwise_different']} | {device['over_tolerance']} | {device['max_abs_difference']:.12g} |")
    gpu=a['results'][1]
    body=f'''# R-2026-10-13-107：归档真实轨迹的终点梯度隔离

关联 **E-266 / D-218**，承接[真实CFM梯度与BN安全重算](2026-10-13-real-joint-cfm-gradients-and-bn-safe-replay.md)。本轮完成旧失败分项核对、同一真实轨迹的CPU/GPU终点反向隔离及全部原始叶梯度复算。状态为**诊断完成；本地GPU终点坐标等价存在1项失败；原完整RK4组合门仍未通过**。没有加载研究checkpoint、运行学习网络、新增参数VJP、优化器更新或封存输出读取。

## 原失败属于哪一段

重新核验E163归档的diagnostic/manifest/协议与先前全布局review关联。原Scott26/144123/cold_start有四活动窗、60个独占提交帧，552个参数张量共156042224坐标。原CFM的original_total梯度、normal/checkpoint输出、两路径generated/entry、B1、CFM标量、八终点标量、field counts和状态恢复均通过；失败是weighted rollout VJP与派生total。

先前完整CPU分量review的weighted原门超差154961坐标、416参数，保留原rtol1e−4/atol1e−6、原fresh参考及其负终态。本轮仅核验其绑定与摘要，不重新读取7.5GB全部参数梯度或冒充新全布局GPU复跑。E265的BN隔离修复解决train重算状态副作用；旧E163的B1本已相同，不能把该修复称为旧联合门失败的解释。

## 隔离检查使用了什么真实内容

使用旧E163保存的combined/reference generated数组，SHA均为`629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72`，shape1×60×192、float32，两份逐值相同。GT/统计来自原冻结E161输入包，保持Scott26/source0、score0:60的对应，不用新四来源输入替换它。

原`compute_rollout_objectives`和旋转/关节/表达布局源码哈希与旧协议一致。把该真实输出当可微叶张量，在CPU及本机4070 SUPER分别计算原8项终点损失，然后比较：一次联合加权VJP；8项分别VJP后在CPU按固定顺序float32 alpha-add累加。每项系数仍0.125，属于原工程配方，未选择新的正式训练lambda。

每设备执行9次**输出叶张量VJP**，不经过生成网络，也不是156M参数VJP。两个独立进程共18次叶VJP、0次模型调用。没有模拟轨迹或模拟模型替代此诊断。原始8项/联合/参考梯度全部导出，每设备10个数组、11520坐标/数组。

## 具体数值结果

| 设备 | 比较坐标 | 逐位/逐值不同坐标 | 超原描述性容差坐标 | 全局最大绝对差 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

两路径的本地8项标量均相同。GPU重算8项标量与旧远端GPU记录逐值相同；CPU的高阶项存在少量跨设备数值变化，例如gesture jerk差0.0625、face jerk差0.015625，完整8项保留。CPU并不是旧GPU路径的逐位参照。

GPU唯一超差为flat index{failed['flat_index']}，即**零基frame{failed['frame']}、标准化通道{failed['normalized_channel']}、{failed['joint']}的{failed['axis']}轴角通道**。参考梯度{failed['reference']:.12g}，联合VJP梯度{failed['joint_VJP']:.12g}；差{failed['absolute_difference']:.12g}，原描述性允许差{failed['allowed']:.12g}。这是损失对标准化轴角输出的导数差，不是姿态角误差或感知质量分数。属于手势8460坐标；面部3060坐标均在容差内。

在这同一输出上，等价差异已经在进入网络参数反向之前出现，缩小了需要检查的计算范围。它不说明原154961个参数失败均由此1个坐标造成，也不能排除网络反向自身的float32分配/累加差异。叶张量和网络参数采用相同数值容差作描述，也不使两者验收对象等价。

该点8终点间末端贡献的抵消倍率（加权绝对贡献和/参考绝对值）约{failed['endpoint_component_cancellation_ratio']:.9f}，仅为本点观察；不据此解释共享旋转/时间算子内部的抵消、判断精确数学导数或选择权重。

## 全量原始数组与训练分支桥接

作者在独立CPU进程重读两设备全部20数组，核对形状/dtype/有限值，按固定顺序重新构造参考，11520坐标均逐位复现；另以float64计算差和原容差，重得CPU0/GPU1超差及8876/8792逐位不同坐标。原始数组可供后续复核；当前属于作者自检，不声称新增独立审查。

新四来源bank与旧E161bank的AA mean/std、face mean/std四组统计逐位一致，原CFM factory、trainer.forward/backward_G、FM、前缀及恢复源码也与旧绑定一致，补充sem可按原字段契约组装。但两种batch不同：

| 契约 | 原E163 original_total | E264/E265近期检查 |
|---|---|---|
| batch | 同一Scott26四连续窗0–3 | 四不同训练来源的各自第一窗 |
| 条件 | 原trainer自动0.2 cold/0.8 GT-known随机混合 | cold/known20两种显式诊断极端 |
| RNG种子 | 1144123 | 263123 |
| 原始sem | 有，原bank字段 | 有，E263补充字段 |

因此近期完整CFM检查是额外的真实源/状态证据，不能冒充旧batch replay或把它的2/2计为原cold_start/self_history滚动组合2/2。[桥接回执](../../{NS}/training_branch_bridge_v1.json)保留具体shape、speaker ID和相同统计。

## 成本、资源与下一项

CPU/GPU两进程外层{a['outer_elapsed_seconds']:.3f}秒，树RSS峰值{a['peak_tree_RSS_bytes']}字节；GPU阶段最高allocated{max(c['CUDA_peak_allocated_bytes'] for c in gpu['costs'])/2**20:.3f}MiB。冻结owner180秒、worker60秒、watchdog75秒、RSS2GiB、allocator512MiB、输出8MiB。原Windows Job/QPC/RSS监督及STOP机制复用，原Popen/Job均关闭、Job为空。计时含目标指标的前向和CPU梯度复制，不是网络训练吞吐；固定顺序首调用开销也不作单VJP加速结论。RSS/CUDA边界不冒称OS硬物理隔离。

下一项是仍在同一归档轨迹上，把真实共享中间量依次设为叶：物理旋转矩阵/面部系数，再到局部角速度。用原生产helper、支持和归约公式保持8项标量不变，对全部时间/关节/通道比较联合和分项反向，区分数值差异在何处出现。设计见[共享算子分段](../../{NS}/next_shared_operator_cut_design_v1.json)，目前尚未实现/执行；不挑选该1个失败坐标代替全范围检查。

原完整RK4两例仍0/2，quality NOT_EVALUATED、训练NO_GO、默认RK4/50，论文正文未改。原件：[冻结协议](../../{NS}/protocol_v1.json)、[CPU/GPU真实终态](../../{NS}/actual_outcome_v1.json)、[CPU全部叶梯度](../../{NS}/cpu_leaf_gradients_v1.npz)、[GPU全部叶梯度](../../{NS}/gpu_leaf_gradients_v1.npz)、[全量作者复核](../../{NS}/author_review_v1.json)、[原CFM源函数行号](../../{NS}/source_bridge_evidence_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_text(body,encoding='utf8')
    link='records/'+Path(RECORD).name
    insert('paper-workbench/tasks.md','> **2026-10-13 E266真实归档终点反向隔离**：'+brief+'见[R107]('+link+')。\n\n- [x] P1 按原Scott60帧轨迹/GT/源码完成CPU/GPU终点叶VJP隔离，导出全部20梯度数组并复算；核原CFM与新四来源输入桥接，不替代原参数门。')
    insert('paper-workbench/experiments.md','| E-266 | 原真实轨迹终点反向隔离 | 原Scott26/144123/cold60帧；CPU/GPU各9叶VJP，0模型/参数VJP | 11520坐标CPU超原容差0/GPU1（frame23/LArm1/x）；全部原始数组复算；原CFM/输出/B1等gate通过但旧weighted仍失败 | [R107]('+link+')、[review](../'+NS+'/author_review_v1.json) | 输出叶与参数gate不同，不能解释全部旧154961参数失败；未改容差/配方 | 数值差异在模型反向之前已观察，下一项共享算子分段；训练NO_GO |\n',True)
    insert('paper-workbench/records/README.md','| R-2026-10-13-107 | 2026-10-13 | [原归档轨迹的终点梯度隔离]('+Path(RECORD).name+') | E-266；D-218 | 原真实输出CPU/GPU叶梯度与全数组复核；局部GPU超差1，作者自检 |\n',True)
    insert('paper-workbench/decisions.md','## 2026-10-13 D-218：先沿共享终点算子定位数值差异，保留原参数等价门\n\n'+brief+' 近期CFM两例与原Scott四窗batch不同；BN修复不是旧B1通过时的失败解释。下一项全帧/全关节真实中间量切分，不放宽1e-6/1e-4或从梯度选择lambda。见[R107]('+link+')。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):insert(path,'> **2026-10-13 E266真实归档终点反向隔离**：'+brief+'见[当前记录]('+RECORD+')。')
    print('DOCUMENTED_E266_SAVED_ENDPOINT_ISOLATION')


def finalize():
    rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        rows.append(dict(command=command,exit_code=r.returncode,stdout=r.stdout.decode('utf8','replace'),stderr=r.stderr.decode('utf8','replace'),
            stdout_base64=base64.b64encode(r.stdout).decode('ascii'),stderr_base64=base64.b64encode(r.stderr).decode('ascii')))
    save('workbench_check_v1.json',dict(rows=rows))
    assert [x['exit_code'] for x in rows]==[0,0,1]
    assert '27 open / 237 done' in rows[1]['stdout'] and 'broken links     : 0' in rows[1]['stdout'] and 'manuscript flags : 0' in rows[1]['stdout']
    assert [x.strip() for x in rows[2]['stdout'].splitlines() if x.strip().startswith('- ')]==['- missing chapter: 致谢','- task board contains 27 open tasks']
    for name in ('protocol_v1.json','review_protocol_v1.json'):
        p=json.loads((ROOT/NS/name).read_bytes())
        for row in p['materials']+p.get('sources',[])+p.get('protected',[]):
            b=row.get('binding',row);assert bind(b['path'])==b
    r=json.loads((ROOT/NS/'author_review_v1.json').read_bytes());assert [x['over_tolerance'] for x in r['reviews']]==[0,1]
    assert r['gradient_arrays_fully_reviewed'] and not r['independent_review']
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    assert query.returncode==0
    pids=[json.loads(x.read_bytes())['worker_pid'] for x in (ROOT/NS).glob('request_*.json')]
    observed=[int(line.split(',')[0].strip()) for line in query.stdout.decode('utf8','replace').splitlines() if line.split(',')[0].strip().isdigit()]
    assert not set(pids)&set(observed)
    save('post_GPU_inventory_v1.json',dict(command=query.args,stdout=query.stdout.decode('utf8','replace'),stderr=query.stderr.decode('utf8','replace'),original_worker_pids=pids,original_workers_absent=True))
    target=ROOT/'paper-workbench/DASHBOARD.md';text=target.read_text(encoding='utf8')
    target.write_text(text.replace('# 论文动态总览\n','# 论文动态总览\n\n> **当前E266梯度差异定位**：原CFM/输出/标量/B1/state通过，失败在weighted rollout。真实60帧终点叶梯度CPU超原容差0/GPU1，frame23左前臂x通道；全部数组复算，差异已在网络参数反向前出现。下一项共享算子分段，原参数门0/2、默认50/训练NO_GO。见[R107](records/'+Path(RECORD).name+')。\n',1),encoding='utf8')
    save('final_receipt_v1.json',dict(status='COMPLETE_SAVED_TRAJECTORY_ENDPOINT_ISOLATION_AND_SOURCE_BRIDGE_ARCHIVE',
        members=[bind(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/NS).iterdir()) if x.is_file()],record_binding=bind(RECORD),
        documenter_binding=bind('assets/document_e266_endpoint_isolation_v1.py'),coordinates_per_device=11520,
        CPU_leaf_failures=0,GPU_leaf_failures=1,actual_endpoint_VJPs=18,new_model_calls=0,new_parameter_VJPs=0,
        optimizer_updates=0,checkpoint_deserialization=False,original_workers_closed=True,
        original_full_RK4_gradient_gate_completion='0/2 unchanged',original_rejected_evidence_preserved=True,
        formal_thesis_unchanged=True,workbench_open=27,workbench_done=237,broken_links=0,
        independent_review=False,quality='NOT_EVALUATED',training_authorized=False))
    print(json.dumps(dict(status='COMPLETE_E266_ARCHIVE',final=bind(NS+'/final_receipt_v1.json'))))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--document','--finalize')
    document() if sys.argv[1]=='--document' else finalize()
