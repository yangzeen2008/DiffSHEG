# -*- coding: utf-8 -*-
"""Document a completed standalone full-chain branch efficiency/quality pair."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e256_own_history_branch_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-branch-own-history-cost-quality.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());q=json.loads((OUT/'quality_metrics_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes());audit=json.loads((OUT/'actual_self_review_v1.json').read_bytes())
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and audit['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT'
    reference,candidate=a['results'];ratio=reference['sampling_seconds']/candidate['sampling_seconds'];saving=100*(1-candidate['sampling_seconds']/reference['sampling_seconds'])
    stats={(x['variant'],x['scope']):x['statistics'] for x in q['aggregate_rows']};ref,can=stats[('reference','complete180')],stats[('candidate','complete180')]
    arm_pct=100*(can['pose']['arm']['pose_rms_deg']/ref['pose']['arm']['pose_rms_deg']-1)
    brief=f'完整自身历史实测：表情50/姿态25候选采样{candidate["sampling_seconds"]:.2f}秒，原50步{reference["sampling_seconds"]:.2f}秒，减少{saving:.2f}%（{ratio:.3f}倍）；四片完整表情逐位相同，合并手臂误差{arm_pct:+.3f}%。单种子/固定顺序，默认50/训练NO_GO。'
    metrics=[('手臂RMS°','pose','arm','pose_rms_deg'),('手指RMS°','pose','finger','pose_rms_deg'),('嘴/颌RMSE','face','mouth_jaw','rmse'),('手臂jerk代理/GT','pose','arm','jerk_over_gt'),('手指jerk代理/GT','pose','finger','jerk_over_gt'),('手臂最大提交接缝转角°','pose','arm','seam_step_max_deg'),('手臂幅度/GT','pose','arm','amplitude_over_gt')]
    table_rows=''.join(f"| {name} | {ref[section][group][key]:.8f} | {can[section][group][key]:.8f} | {100*(can[section][group][key]/ref[section][group][key]-1):+.3f}% |\n" for name,section,group,key in metrics)
    cases={(x['variant'],x['clip']):x['statistics'] for x in q['case_rows'] if x['scope']=='complete180'}
    case_rows=''
    for clip in p['clips']:
        x,y=cases[('reference',clip)],cases[('candidate',clip)];case_rows+=f"| {clip} | {x['pose']['arm']['pose_rms_deg']:.8f} | {y['pose']['arm']['pose_rms_deg']:.8f} | {100*(y['pose']['arm']['pose_rms_deg']/x['pose']['arm']['pose_rms_deg']-1):+.3f}% | {x['face']['mouth_jaw']['rmse']:.8f} |\n"
    body=f'''# 表情50/姿态25：完整自身历史的实际成本与质量

日期：2026-10-13；E-256；D-209；R-2026-10-13-098。

{brief}

## 设计与完整执行

在E255完整50步分支重放通过后，固定原E9 checkpoint、原开放bank、四条已见train片、seed144123。原联合RK4/50与表情50/姿态25原型各在新GPU进程中生成16窗口[4,34,192]；首窗提交[0:30]，之后提交[20:30]，每次只取自身上一窗[10:30]的20帧前缀。每种方法提交四片×180=720帧，两种方法共1440帧槽，唯一GT为720帧，跨方法复用。重叠窗、帧与关节不当作独立样本。

执行顺序预先固定为原50→候选；每窗seed=144123+window_index，两算法实际CUDA RNG SHA逐窗相同。无GT前缀、共享50步历史、跨方法缓存、额外预热、平滑或默认配置修改。候选每窗从自身历史新建表情阶段缓存，姿态生成后释放；下一窗重新构建。

原50步全部16窗、全部4×16×34×192输出逐位回放原E251同种子链。候选虽有不同的姿态自身历史，全部4×16×34×51表情输出仍逐位等于原50链，且提交180帧表情逐位相同。这是本次完整自身历史的实际验证，超出了E255仅使用保存50历史的单窗证据。

## 本次独立链采样成本

| 方法 | 同步采样总秒数 | chain wall秒数 | 实际音频/表情/姿态分支调用 |
|---|---:|---:|---|
| 原联合RK4/50 | {reference['sampling_seconds']:.7f} | {reference['chain_wall_seconds']:.7f} | 3200 / 3200 / 3200 |
| 表情50/姿态25 | {candidate['sampling_seconds']:.7f} | {candidate['chain_wall_seconds']:.7f} | 3216 / 3216 / 1600 |

同步采样计时由16个原QPC整数区间相加，包含噪声生成、实际模型/分支观察开销，以及候选缓存的构建、存储统计和释放；不含条件准备、设种子、D2H、保存与参数SHA。另保存chain wall，包含准备与逐窗持久化。候选成本没有借用另一算法的预建缓存。

本次采样成本减少{saving:.6f}%，原50/候选比值{ratio:.9f}。不能写成“两倍加速”：姿态调用虽减半，表情与音频继续执行50步并各有一次端点评估。完整实验启动、加载、两个链、导出、状态复核及回收合计{a['outer_elapsed_seconds']:.3f}秒；该值是整个配对的总端到端时间。每算法单独启动至退出的完整端点未另外保存，不虚构每算法端到端加速比。

原算法有额外joint前钩子，两个算法均保存实际分支计数并接受预算观察；计时含这些开销。只有一个种子、一次固定顺序配对，窗口不是独立计时重复，未给置信区间或宣称无偏总体速度。下一次反向顺序/第二种子复测后才扩大速度叙述。

## 完整180帧联合质量

| 指标 | 原50步 | 候选 | 相对变化 |
|---|---:|---:|---:|
{table_rows}
嘴/颌与所有其他表情区域的误差、幅度、越界数量完全相同，因为完整表情原数组逐位相同。手臂误差略增，手指误差略降，手指jerk代理略增；不因某项下降称为总体更平滑。jerk是局部旋转增量的有限差分描述，不是协变导数。保留动作幅度/GT，防止少动被当成质量改善。

| 片段 | 原50手臂RMS° | 候选手臂RMS° | 相对变化 | 嘴/颌RMSE，两算法相同 |
|---|---:|---:|---:|---:|
{case_rows}
Solomon原嘴/颌RMSE0.06579094完整保持；没有重现原联合25步同种子嘴/颌+16.37%的退化。它的手臂误差仍略增，Lawrence也增加，均保留。不能用合并变化小宣称非劣，未设正式非劣门限。

完整180/冷30/继续150三种scope、全部24单例质量行与6合并行、左右手指/上脸/嘴颌/jawOpen/眉、幅度、范围越界及分母保留。从原数组直接rotvec→quaternion点积角、math.fsum复算30行手臂RMS/PCK与嘴/颌RMSE，通过。公式复用版本保留原件；评分扩展只把旧“跨种子复用GT”元数据改成“一种子、跨方法复用GT”，数值公式未改。

## 资源、状态与证据边界

parent PID {a['parent_pid']}；原50/candidate worker PID {reference['pid']}/{candidate['pid']}。原600秒owner、240秒worker、270秒watchdog、2秒cleanup及4GiB树RSS/2GiB CUDA/8MiB raw+1MiB reserve保持。树RSS峰值{a['peak_tree_rss_bytes']}字节；原50/候选CUDA allocated峰值{reference['whole_worker_cuda_peaks']['allocated']}/{candidate['whole_worker_cuda_peaks']['allocated']}字节。候选缓存引用的唯一tensor storage峰值{candidate['cache_referenced_storage_peak_bytes']}字节，包含已有条件，不把它称为纯新增显存；每窗另保存释放缓存后的allocator当前占用。

原暂停出生后归属kill-on-close Job再resume、STOP.json、QPC期限、真实分支调用上限和树RSS检查沿用。两份Popen的8阶段物理关闭与最终空Job/checked close通过。参数/buffer完整原encoder SHA前后不变，requires_grad=false、grad=None、更新0；没有训练、sealed输出或默认推理修改。1794份旧原件raw SHA/id5保持；作者自检，independent_review=false。CPU质量评分{q['elapsed_seconds']:.3f}秒，观测峰值RSS{q['observed_peak_rss_bytes']}字节；30秒/2GiB为观测约束，未宣称CPU OS硬限制。

## 论文用途与下一项

这项开发实验给出可直接描述的效率—质量证据：利用既有表情→姿态条件路径，分配不相同的分支求解预算，在本次四片完整自身历史中保持原50步表情，同时降低实际采样成本，姿态指标有小幅变化。未匹配其他方法训练预算，未用未见测试片，没有新颖性或方法整体优越性结论。

下一项固定候选不改参数，在seed244123按候选→原50的反向顺序复测，并补每算法父进程case起止QPC端点，核对完整自身历史表情一致性、成本、缓存和逐片姿态例外。当前仅提出设计，未执行；不先改默认推理或写成正式非劣结论。

默认RK4/50，quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET、完整梯度科学完成0/2、训练NO_GO。正式论文正文保持原字节和SHA。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[真实执行](../../{NS}/actual_outcome_v1.json)、[全质量统计](../../{NS}/quality_metrics_v1.json)、[作者原数组/计时/关闭复核](../../{NS}/actual_self_review_v1.json)、[单种子评分元数据扩展](../../{NS}/scoring_extension_v2.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E256完整链实测**：'+brief+'见[R098](records/2026-10-13-branch-own-history-cost-quality.md)。\n\n- [x] P1 完成两个独立新GPU进程的16窗完整自身历史、缓存计入成本、全表情逐位保持、24单例/6合并质量与30行复算；固定顺序单种子，默认50/训练NO_GO。')
    table('paper-workbench/experiments.md',f'| E-256 | 分支候选完整自身历史成本/质量 | 原50与表情50/姿态25，各新进程/16窗/四片/seed144123 | 同轮采样101.70→76.93秒（减少24.36%/1.322倍）；全部表情逐位保持；手臂+0.077%，手指jerk略增；关闭通过 | [R098](records/2026-10-13-branch-own-history-cost-quality.md)、[quality](../{NS}/quality_metrics_v1.json) | 单种子固定顺序开发证据；非总体/非正式非劣 | 完整链实测；下一项第二种子反向顺序，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-098 | 2026-10-13 | [分支候选完整自身历史成本与质量](2026-10-13-branch-own-history-cost-quality.md) | E-256；D-209 | 成本减少24.36%，全表情逐位保持，姿态例外保留；单种子作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-209：保留分支候选，先反向顺序/第二种子复测\n\n'+brief+' 本次采样计入缓存，完整表达逐位保持，但姿态有增减、固定顺序单种子无置信区间。下一项seed244123候选→原50，补父进程case端点；不改候选、不改默认、不宣称正式非劣。见[R098](records/2026-10-13-branch-own-history-cost-quality.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E256完整链实测**：'+brief+'见[当前记录]('+RECORD+')。')
    spec=importlib.util.spec_from_file_location('e256_runner',ROOT/'assets/probe_e256_own_history_branch_v1.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    design=dict(status='PROPOSED_NOT_EXECUTABLE_SECOND_SEED_REVERSED_PAIR',seed=244123,order=['candidate','reference'],fresh_process_each=True,windows=16,batch_size=4,committed_frames=180,candidate_implementation_changed=False,
        reference_path='logs/e251_self_history_quality_20261013/generated_50_244123.npy',same_own_history_and_per_window_noise=True,cache_build_release_each_candidate_window=True,parent_case_QPC_start_end_required=True,
        measures=['sampler and chain wall','per-case parent end-to-end QPC','actual head counters and cache/CUDA/RSS','per-clip pose/face in all three scopes'],expected_counts=p['cases'],authority_issued=False,execution_ready=False,optimizer_updates=0,formal_margin='NOT_SET',training_admission='NO_GO')
    runtime.save('next_second_seed_design_v1.json',design)
    print(json.dumps(dict(status='DOCUMENTED_E256_COMPLETE_BRANCH_PAIR',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e256_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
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
