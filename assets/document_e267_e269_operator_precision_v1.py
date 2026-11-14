# -*- coding: utf-8 -*-
"""Archive true operator cuts, pullback cancellation and precision boundary."""
from pathlib import Path
import base64,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
CUT='logs/e267_shared_operator_cuts_20261013'
GEO='logs/e268_geometry_pullback_conditioning_20261013'
PREC='logs/e269_endpoint_float64_contrast_20261013'
RECORD='paper-workbench/records/2026-10-14-shared-geometry-gradient-and-precision-diagnosis.md'


def bind(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,data):
    path=ROOT/PREC/name;assert not path.exists()
    path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def insert(path,text,table=False):
    target=ROOT/path;lines=target.read_text(encoding='utf8').splitlines(True)
    index=next(i+1 for i,line in enumerate(lines) if line.startswith('|---')) if table else 1
    lines.insert(index,text if table else '\n'+text+'\n');target.write_bytes(''.join(lines).encode('utf8'))


def document():
    review=json.loads((ROOT/PREC/'author_review_r2.json').read_bytes())
    assert review['status']=='COMPLETE_AUTHOR_ALL_OPERATOR_AND_PRECISION_ARRAY_REVIEW'
    cut=json.loads((ROOT/CUT/'actual_outcome_v1.json').read_bytes());geo=json.loads((ROOT/GEO/'actual_outcome_v1.json').read_bytes());precision=json.loads((ROOT/PREC/'actual_outcome_v1.json').read_bytes())
    prec_report=precision['results'][0]
    plan_sources=['models/flow_matching.py','models/transformer.py','utils/rollout_stage0_optimized.py',
        'assets/probe_e265_state_safe_cfm_gradients_v1.py','assets/probe_e269_endpoint_float64_contrast_v1.py',
        'assets/development_sampling_owned_job_construction_v1.py','assets/development_sampling_qpc_contract_v1.py','assets/development_sampling_popen_close_v1.py']
    checkpoint=json.loads((ROOT/'logs/e265_state_safe_cfm_gradient_pair_20261013/protocol_v1.json').read_bytes())
    checkpoint=next(x['binding'] for x in checkpoint['materials'] if x['role']=='checkpoint')
    old_inputs=json.loads((ROOT/'logs/e266_saved_endpoint_vjps_20261013/protocol_v1.json').read_bytes())
    save('next_real_single_window_cotangent_design_v1.json',dict(status='PROPOSED_REAL_RK4_50_FIRST_COMMIT_COTANGENT_ISOLATION',
        prerequisite_binding=bind(PREC+'/author_review_r2.json'),sources=[bind(x) for x in plan_sources],
        material_bindings=[x['binding'] for x in old_inputs['materials'] if x['role']=='bank']+[bind(PREC+'/gpu_leaf_gradients_v1.npz')],
        checkpoint_expected_historical_binding=checkpoint,checkpoint_revalidated_this_turn=False,
        case='Same original Scott26 source0/window0/seed144123, real E9 eval-mode model',
        actual_sampler='Original RK4/50, real34-frame window, cold empty prefix; normal/checkpoint output parity required',
        cotangent_scope='All192 channels of first30 natural committed frames; saved full60-frame endpoint cotangents cropped by ownership, no failing-coordinate selection',
        comparisons=['Quantify casting fixedfloat64 endpoint cotangents into actualfloat32 output seeds before testing network pullback.',
            'Compare one actual parameter VJP driven by the fixed CPU float32 weighted seed sum with eight actual parameter VJPs followed by the same CPU float32 alpha-add.',
            'Separate saved fixed-cotangent J-transpose-v from a live whole-rollout loss derivative; the saved cotangents are not recomputed at the new output.',
            'Record every named parameter gradient including None/zero, numerical differences, source/mode/RNG/model/buffer identity and true owned-resource closure.'],
        coefficient=.125,no_training_weight_or_threshold_selection=True,
        proposed_owner_seconds=600,proposed_worker_seconds=240,proposed_RSS_bytes=6<<30,proposed_CUDA_allocator_bytes=6<<30,
        proposed_field_call_cap=2200,proposed_parameter_VJPs=9,proposed_export_bytes=32<<20,
        all_budgets_require_review_with_actual_implementation_before_execution=True,
        partial_graph=True,does_not_replace_original_four_active_window_case=True,
        runtime_implementation_ready=False,execution_ready=False,new_model_run_authorized_by_this_design=False,
        optimizer_updates=0,training_authorized=False,training_admission='NO_GO',original_full_RK4_gradient_gates_complete='0/2 unchanged',quality='NOT_EVALUATED'))
    point=review['geometry_exemplar'];qualified=review['float64_review']
    rows=[]
    for case in review['cut_reviews']:
        for key,value in case['comparisons'].items():rows.append(f"| {case['cut']} | {key} | {value['coordinates']} | {value['over_tolerance']} | {value['bitwise_different']} | {value['maximum_abs_difference']:.12g} |")
    brief='同一真实轨迹的共享算子分段完成；左前臂回传9项绝对和约282、净值0.026，相消倍率约1.09万。float64联合/分项梯度最大差9.1e-13，但对旧float32参考仍125坐标超原门；仅支持局部精度敏感性，不替代原滚动参数门或训练准入。'
    body=f'''# R-2026-10-14-001：共享旋转反向与精度敏感性

关联 **E-267 / E-268 / E-269 / D-219**，承接[归档轨迹终点梯度隔离](2026-10-13-saved-trajectory-endpoint-gradient-isolation.md)。本轮完成真实共享算子分段、实际旋转雅可比/回传复现与float64精度对照，并逐值复核全部43个原始数组。4个独立GPU worker，共42次输出/中间量VJP，**模型调用/新参数VJP/优化器更新均0**；未加载研究权重或读取封存输出。原完整四窗RK4组合检查仍0/2、训练NO_GO，quality NOT_EVALUATED，作者自检非独立审查。

本轮跨日归档为10月14日；已冻结的运行namespace仍保留`20261013`，不因日期变化改名或覆盖原件。

## 已缩小的数值范围

仍使用E163 Scott26/144123/cold_start已保存的真实60帧输出、原GT/统计和原生产helper。E267分别切断两个中间量的上游图：物理旋转矩阵/面部系数；旋转矩阵/一阶局部角速度/面部系数。调用真实`_physical`、`_temporal`、`_rotation_log`、`_summarize`和支持函数，保留原8项公式、全部60帧/47关节/51面部通道，未模拟模型或改写生产模块。

两段8项标量都与E266 GPU结果**逐值一致**。比较原联合一次VJP与八分量VJP的固定顺序CPU float32加权和：

| 分段 | 中间量 | 比较坐标 | 超描述性容差坐标 | 逐值不同坐标 | 最大绝对差 |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

使用原1e−6/1e−4数值作描述，不把不同单位的矩阵/角速度/轴角失败率作同一验收对象。physical矩阵超差2处分别为零基frame0/RHandM1矩阵元素与frame41/RHandM2矩阵元素；它们不是原frame23/LArm1轴角超差的一一映射。

将两段梯度通过真实上游几何传回轴角/面部后，都重现frame23/LArm1/x的1处超差。两段的**联合梯度回传结果与E266原联合梯度全部11520坐标逐位相同**；分项先合并、再经过几何的参考回传与E266“每项先经过几何、再CPU合并”存在差异。这个对照保留了真实链式法则，同时显示float32下改变梯度合并位置会改变数值路径。

angular段的8319角速度坐标均在容差内，矩阵pose支路25380坐标逐位相同，但回传到轴角后仍超差。**中间量在容差内，不保证上游投影后的相对/绝对门也通过**。尚未据此定位某一CUDA kernel，也不宣称解释旧156M参数的全部154961超差坐标。

## 实际几何雅可比揭示了局部强相消

E268在同一实际float32归一化输出上，对真实`_physical`逐个矩阵元素求反向。该函数仅广播固定统计并逐关节转换轴角，利用这个源码可见的逐点结构，通过9次输出元素和VJP记录全部2820个旋转的9×3雅可比块，共76140个float32导数元素。面部到旋转梯度为零；另两次真实几何回传全部11520坐标逐位重现E267。

对已知frame23/LArm1/x点，按实际float32矩阵梯度与实际float32雅可比作float64乘积/求和：

| 路径 | 9项绝对贡献和 | 贡献和 | 相消倍率 | 实际GPU回传 |
|---|---:|---:|---:|---:|
| 联合 | {point['joint']['sum_abs']:.9f} | {point['joint']['sum_float64_of_measured_f32_terms']:.12f} | {point['joint']['cancellation_ratio']:.3f} | {point['joint']['actual_GPU_pullback']:.12f} |
| 先合并分项 | {point['reference']['sum_abs']:.9f} | {point['reference']['sum_float64_of_measured_f32_terms']:.12f} | {point['reference']['cancellation_ratio']:.3f} | {point['reference']['actual_GPU_pullback']:.12f} |

局部9项梯度贡献从约−81到+55，抵消后只有约−0.026；相消倍率约1.09万。该点9个矩阵输入梯度差都在其矩阵数值门内，实际轴角回传差仍为1.443e−5。测得的雅可比对输入梯度差的投影约6.482e−6，其余差异不能简单作为某个操作的因果贡献比例。

这是已测float32雅可比的描述性float64收缩，不是精确数学雅可比或高精度导数oracle；也未证明其他失败点具有相同相消机制。它支持**这个局部回传对舍入/求和位置较敏感**，不表示该数学目标或整个模型必然无效，更不证明动画质量已经改善。

## 高精度自洽，仍不能替换旧参考

E269把同一归档float32输出/GT的数值精确cast到float64，调用未改的原8项终点公式及0.125工程系数；自动微分和分量参考累加都使用float64。全部11520坐标的联合/分项最大差为**9.094947017729282e−13**，按原描述性数值门超差0。

但是两条float64路径与旧GPU float32对应参考的数值不同：联合路径124坐标、分项参考125坐标超过原float32门，最大差分别约0.00332791/0.00332646。该点高精度分项梯度约−0.025505882499，旧float32分项梯度约−0.025902062654。**更高精度的自洽不等于满足旧float32逐坐标参考**。

高精度8项标量也有相应数值变化，保留完整差值；例如手势jerk+0.073735573、面部jerk+0.098434354。未改的`clamp_min(.01)`在两dtype的实际表示不同，最大有效std差{prec_report['effective_std_floor_difference_max']:.12g}，此细节单独记录；没有重写统计文件或把高精度输出冒充原float32逐位回放。

这些结果支持在本点继续研究数值精度敏感性。float64不是本轮选定的训练/推理默认，更没有放宽原门或把旧失败改为通过。

## 资料复核、字段问题与资源退出

CPU作者复核全部physical14数组、angular16数组、geometry3数组、float64终点10数组，重算所有参考累加、超差计数、雅可比贡献和局部相消倍率，并核对连接/None、形状、dtype、有限值及材料身份。原43数组均保留，未再GPU重跑。

初版作者脚本误以为跨精度报告包含`bitwise_different`字段而停止；v1源码/协议和[失败回执](../../{PREC}/author_review_failure_v1.json)保留。r2校验实际报告三项必需字段，并从完整数组另算差异数。E269 worker的参考说明文本继承了旧float32标签，实际协议、执行源码、全部10数组都证明使用float64；[限定元数据视图](../../{PREC}/qualified_float64_result_r2.json)显式更正说明并保留原始JSON，未把标签问题变成算法或数值改变。

E267外层5.250秒；E268外层2.453秒，实际9雅可比+2回传约0.048秒；E269外层2.813秒。每次预冻结owner180秒、worker60秒、watchdog75秒、树RSS2GiB、CUDA allocator512MiB、输出8MiB。沿用真实Windows Job/QPC/树RSS及STOP机制，4个GPU worker原句柄和Job均关闭、Job为空。所记显存为对应计算阶段allocator观测，不冒称OS硬物理隔离或模型训练吞吐。

## 下一项与论文边界

下一项设计是**真实E9的RK4/50单窗固定cotangent VJP**：只取原Scott输入和自然第一提交块的全部30帧/192通道，用完整归档终点梯度作固定方向，检查剩余“输出→真实网络参数”反向是否也有合并位置/seed量化差异。需要先实现并核准实际计数与预算；不是把固定方向当新模型完整动态损失，也不冒充原四活动窗cold_start/self_history两例门槛。

当前原完整滚动组合0/2、训练NO_GO、quality NOT_EVALUATED、formal_margin NOT_SET、默认RK4/50保持，论文正文未改。原件：[共享算子真实终态](../../{CUT}/actual_outcome_v1.json)、[实际几何雅可比与回传](../../{GEO}/actual_outcome_v1.json)、[float64真实终态](../../{PREC}/actual_outcome_v1.json)、[全部数组作者复核](../../{PREC}/author_review_r2.json)、[限定float64元数据](../../{PREC}/qualified_float64_result_r2.json)、[下一项真实单窗设计](../../{PREC}/next_real_single_window_cotangent_design_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_text(body,encoding='utf8')
    link='records/'+Path(RECORD).name
    insert('paper-workbench/tasks.md','> **2026-10-14 E267–E269共享算子/精度诊断**：'+brief+'见[R001]('+link+')。\n\n- [x] P1 两段真实中间量切分保持8项标量，导出全部梯度/连接和回传，原联合轴角梯度逐位复现。\n- [x] P1 记录全部2820个旋转实际9×3雅可比，复現左前臂GPU回传并量化局部相消，未宣称数学精确oracle。\n- [x] P1 同一公式float64精度对照与全部43数组CPU复核，保留125旧参考超差、std表示差及报告标签/字段修正，未GPU重跑或改原门。')
    insert('paper-workbench/experiments.md','| E-269 | 真实终点float64精度对照 | 原Scott60帧/8终点公式；GPU9叶VJP，CPU float64参考 | 联合/分项差9.1e-13；对旧float32对应参考仍124/125坐标超差，全部数组复核 | [R001]('+link+')、[限定view](../'+PREC+'/qualified_float64_result_r2.json) | 高精度自洽不替代旧参考；原标签更正，原门保持 | 精度敏感性证据，非训练/默认改动 |\n| E-268 | 真实旋转雅可比/回传 | 全60帧47关节，9color+2几何VJP，0模型 | 2820块76140导数；GPU回传逐位复现，左前臂9项绝对和282/净0.026，相消1.09万 | [R001]('+link+')、[outcome](../'+GEO+'/actual_outcome_v1.json) | float32实测Jac的float64点积，非精确导数oracle或全模型根因 | 局部舍入/合并位置敏感性量化 |\n| E-267 | 真实共享中间量分段 | 两GPU worker；原60帧全部标量支持，22叶/几何VJP | 物理矩阵超描述门2；角速度/面部0；两联合回传逐位复现旧联合，轴角仍1点超差 | [R001]('+link+')、[outcome](../'+CUT+'/actual_outcome_v1.json) | 不同中间量单位/门对象不可换算；原参数门0/2 | 数值范围缩小到共享几何回传及合并位置 |\n',True)
    insert('paper-workbench/records/README.md','| R-2026-10-14-001 | 2026-10-14 | [共享旋转梯度与精度敏感性]('+Path(RECORD).name+') | E-267；E-268；E-269；D-219 | 强相消与高精度对照，43数组作者复核，原门未准入 |\n',True)
    insert('paper-workbench/decisions.md','## 2026-10-14 D-219：区分局部高精度自洽、旧float32参考与真实网络反向\n\n'+brief+' 不把高精度自洽升格为原156M参数门PASS。下一项以自然提交块全通道固定cotangent做真实单窗反向，区分seed量化/网络合并；明确不是完整滚动损失。见[R001]('+link+')。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):insert(path,'> **2026-10-14 E267–E269共享算子/精度诊断**：'+brief+'见[当前记录]('+RECORD+')。')
    print('DOCUMENTED_E267_E269_OPERATOR_AND_PRECISION_DIAGNOSIS')


def finalize():
    rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        rows.append(dict(command=command,exit_code=r.returncode,stdout=r.stdout.decode('utf8','replace'),stderr=r.stderr.decode('utf8','replace'),
            stdout_base64=base64.b64encode(r.stdout).decode('ascii'),stderr_base64=base64.b64encode(r.stderr).decode('ascii')))
    save('workbench_check_v1.json',dict(rows=rows))
    assert [r['exit_code'] for r in rows]==[0,0,1]
    assert '27 open / 240 done' in rows[1]['stdout'] and 'broken links     : 0' in rows[1]['stdout'] and 'manuscript flags : 0' in rows[1]['stdout']
    assert [x.strip() for x in rows[2]['stdout'].splitlines() if x.strip().startswith('- ')]==['- missing chapter: 致谢','- task board contains 27 open tasks']
    for namespace in (CUT,GEO,PREC):
        p=json.loads((ROOT/namespace/'protocol_v1.json').read_bytes())
        for row in p['sources']+p['materials']+p['protected']:assert bind(row['binding']['path'])==row['binding']
    for name in ('review_protocol_v1.json','review_protocol_r2.json'):
        q=json.loads((ROOT/PREC/name).read_bytes())
        for row in q['materials']:assert bind(row['path'])==row
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    assert query.returncode==0
    workers=[json.loads(x.read_bytes())['worker_pid'] for namespace in (CUT,GEO,PREC) for x in (ROOT/namespace).glob('request_*.json')]
    observed=[int(line.split(',')[0].strip()) for line in query.stdout.decode('utf8','replace').splitlines() if line.split(',')[0].strip().isdigit()]
    assert len(workers)==4 and not set(workers)&set(observed)
    save('post_GPU_inventory_v1.json',dict(command=query.args,stdout=query.stdout.decode('utf8','replace'),stderr=query.stderr.decode('utf8','replace'),original_worker_pids=workers,original_workers_absent=True))
    target=ROOT/'paper-workbench/DASHBOARD.md';text=target.read_text(encoding='utf8')
    target.write_text(text.replace('# 论文动态总览\n','# 论文动态总览\n\n> **当前E267–E269共享几何/精度诊断完成**：左前臂回传局部相消约1.09万；float64两路径差9.1e-13，但对旧float32参考仍125点超原门。43数组复核、4worker回收；下一项真实单窗固定cotangent，原四窗参数门0/2、训练NO_GO。见[R001](records/'+Path(RECORD).name+')。\n',1),encoding='utf8')
    review=json.loads((ROOT/PREC/'author_review_r2.json').read_bytes());assert review['actual_GPU_autograd_calls']==42
    save('final_receipt_v1.json',dict(status='COMPLETE_SHARED_GEOMETRY_AND_PRECISION_DIAGNOSIS_ARCHIVE',
        members=[bind(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/PREC).iterdir()) if x.is_file()],
        cut_outcome_binding=bind(CUT+'/actual_outcome_v1.json'),geometry_outcome_binding=bind(GEO+'/actual_outcome_v1.json'),
        document_binding=bind(RECORD),documenter_binding=bind('assets/document_e267_e269_operator_precision_v1.py'),
        actual_GPU_workers=4,actual_GPU_output_intermediate_VJPs=42,complete_raw_arrays_reviewed=43,
        model_calls=0,parameter_VJPs=0,checkpoint_deserialization=False,optimizer_updates=0,
        original_workers_closed=True,formal_thesis_unchanged=True,old_full_RK4_gradient_gate_completion='0/2 unchanged',
        float64_not_promoted_to_default_or_original_gate=True,metadata_labels_corrected_in_qualified_view=True,
        initial_CPU_review_failure_preserved=True,GPU_runs_repeated_for_review_failure=False,
        workbench_open=27,workbench_done=240,broken_links=0,independent_review=False,quality='NOT_EVALUATED',training_authorized=False))
    print(json.dumps(dict(status='COMPLETE_E267_E269_ARCHIVE',final=bind(PREC+'/final_receipt_v1.json'))))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--document','--finalize')
    document() if sys.argv[1]=='--document' else finalize()
