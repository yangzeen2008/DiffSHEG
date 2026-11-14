# -*- coding: utf-8 -*-
"""Document replication, two-seed descriptive synthesis and input-only next scope."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e257_second_seed_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-branch-second-seed-replication.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());s=json.loads((OUT/'two_seed_summary_v1.json').read_bytes());q=json.loads((OUT/'quality_metrics_v1.json').read_bytes());inventory=json.loads((OUT/'open_validation_input_inventory_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes())
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and s['complete_expression_bitwise_preserved_both_seeds']
    stats={x['variant']:x['statistics'] for x in s['aggregate_rows'] if x['scope']=='complete180'};ref,can=stats['reference'],stats['candidate'];arm_pct=100*(can['pose']['arm']['pose_rms_deg']/ref['pose']['arm']['pose_rms_deg']-1);rep=s['timing_pairs'][1]
    brief=f'第二种子反向顺序复现：采样101.17→76.20秒（减少{rep["sampling_cost_reduction_percent"]:.2f}%），父进程case耗时116.94→92.06秒（减少{rep["parent_case_cost_reduction_percent"]:.2f}%）；两种子完整表情逐位保持，合并手臂误差{arm_pct:+.3f}%。默认50/训练NO_GO。'
    timing=''.join(f"| {x['seed']} | {'原50→候选' if x['order'][0]=='reference' else '候选→原50'} | {x['reference_sampling_seconds']:.7f} | {x['candidate_sampling_seconds']:.7f} | {x['sampling_cost_reduction_percent']:.4f}% | {x['sampling_reference_over_candidate']:.6f} |\n" for x in s['timing_pairs'])
    specs=[('手臂RMS°','pose','arm','pose_rms_deg'),('手指RMS°','pose','finger','pose_rms_deg'),('嘴/颌RMSE','face','mouth_jaw','rmse'),('手臂jerk代理/GT','pose','arm','jerk_over_gt'),('手指jerk代理/GT','pose','finger','jerk_over_gt'),('手臂最大提交接缝角°','pose','arm','seam_step_max_deg'),('手臂幅度/GT','pose','arm','amplitude_over_gt')]
    metrics=''.join(f"| {name} | {ref[section][group][key]:.8f} | {can[section][group][key]:.8f} | {100*(can[section][group][key]/ref[section][group][key]-1):+.3f}% |\n" for name,section,group,key in specs)
    clips=''.join(f"| {x['clip']} | {x['reference_arm_RMS_deg']:.8f} | {x['candidate_arm_RMS_deg']:.8f} | {x['arm_change_percent']:+.3f}% |\n" for x in s['per_clip_arm_rows'])
    baseline=next(x for x in a['results'] if x['variant']=='reference');candidate=next(x for x in a['results'] if x['variant']=='candidate')
    body=f'''# 分支候选第二种子反向顺序复现与两种子汇总

日期：2026-10-13；E-257；D-210；R-2026-10-13-099。

{brief}

## 实现保持与实际复现

固定E255表情50/姿态25原型、原E9 checkpoint、原开放train条件bank及所有参数。采样worker AST与E256完全相同，原型文件raw SHA/id5保持；仅第二种子改为244123，顺序从E256原50→候选改为候选→原50，并增加父进程每case起止QPC观测。引用E256已完成的功能准入，因此候选可以先执行；本轮原50仍逐位重现原E251对应第二种子的全部16窗。

两算法分别用新GPU进程，四片×16窗×180提交帧，逐窗使用各自的上一窗20帧历史；候选缓存每窗重建和释放，不共享预建缓存，GT未进入生成。实际随机流逐窗配对。候选全部表情窗口与提交链均逐位等于原50，并延续第一种子结果；姿态允许出现实测差异，未放宽任何既有等价或预算要求。

## 两次配对的同步采样成本

| 种子 | 顺序 | 原50秒数 | 候选秒数 | 成本减少 | 原50/候选 |
|---:|---|---:|---:|---:|---:|
{timing}
两次采样总和为原50 {s['pooled_timing_descriptive']['reference_seconds']:.7f}秒、候选{s['pooled_timing_descriptive']['candidate_seconds']:.7f}秒，描述性合计减少{s['pooled_timing_descriptive']['cost_reduction_percent']:.6f}%、比值{s['pooled_timing_descriptive']['reference_over_candidate']:.9f}。这是两次配对的汇总，不是置信区间或总体期望加速。

同步计时仍包含噪声生成、候选缓存构建/统计/释放及实际分支观察开销；不混用E251旧单钩子成本。两次实验显示收益不限于一种顺序，但种子与顺序一起变化，未单独识别顺序效应，不能称为已消除顺序偏差。窗口有重叠，不当作32个独立计时样本。原算法有额外joint前钩子，开销包含在报告中。

## 新增每算法父进程case耗时

| 第二种子方法 | 同步采样秒数 | chain wall秒数 | parent case秒数 |
|---|---:|---:|---:|
| 原50 | {baseline['sampling_seconds']:.7f} | {baseline['chain_wall_seconds']:.7f} | {baseline['parent_case_seconds']:.7f} |
| 候选 | {candidate['sampling_seconds']:.7f} | {candidate['chain_wall_seconds']:.7f} | {candidate['parent_case_seconds']:.7f} |

parent case原QPC从Popen之前到子进程退出信号、checked物理句柄关闭、结果读取和校验之后，包含原材料核验、模型加载、生成、保存、状态复核和进程回收；不含下一case或最后共享Job关闭。原字段描述误写为排除结果读取，执行前已保存[口径澄清](../../{NS}/timing_scope_clarification_v1.json)，以实际时点与澄清为准，原整数端点和算术未改。

第二种子parent case成本减少{rep['parent_case_cost_reduction_percent']:.6f}%（{rep['parent_case_reference_over_candidate']:.9f}倍）；这补充采样区间的24.68%收益，说明加载/导出/回收等开销会降低该次总流程收益。整个配对含最终共享Job关闭和旧原件检查为{a['outer_elapsed_seconds']:.3f}秒。E256没有单独case完整端点，未据其构造第一种子parent比值或跨种子平均parent加速。

## 两种子完整180帧联合质量

按原物理SO3/原系数公式重新聚合四片×两种子，每算法8个序列、1440帧槽，唯一GT720帧跨种子与方法复用。48个单例统计完整引用两份已冻结评分，汇总文件只存引用与6个合并行，避免重复原统计突破8MiB输出预算；未删除样本或放宽预算。

| 指标 | 原50 | 候选 | 相对变化 |
|---|---:|---:|---:|
{metrics}
全部表情字节保持，因此嘴/颌、上脸、眉、jawOpen的误差、幅度与越界数量也相同。手臂误差略增、手指误差略降；手指jerk代理与接缝最大角略增，不能写成全面更平滑。jerk为局部旋转增量有限差分描述，不是协变导数；动作幅度同时保留。

| 片段，两种子合并 | 原50手臂RMS° | 候选手臂RMS° | 相对变化 |
|---|---:|---:|---:|
{clips}
Solomon和Lawrence的变化较大，仍完整保留；不只报告合并均值。每个种子的24行单例/6行合并都以直接quaternion点积角和math.fsum作者复算30行，本轮新30行通过；两种子合并手臂RMS及嘴/颌RMSE另由已复核的单种子RMS平方算术核对，原50合并质量回到E251冻结值。

![两次配对成本、三种质量描述与全部片段例外](../../{NS}/paired_cost_quality_v1.png)

图中联合25步仅作质量控制，来自E251相同片段/种子/物理帧公式，其旧计时不与新成本混排。图已从数据重算且像素原件一致，并由作者查看排版；本轮没有新颖性、方法整体优越性或正式非劣证明。

## 资源与下一项

parent PID {a['parent_pid']}，候选/原50 worker PID {candidate['pid']}/{baseline['pid']}；原600秒owner、240秒worker、270秒watchdog、2秒cleanup，4GiB树RSS/2GiB CUDA/8MiB raw+1MiB reserve保持。树RSS峰值{a['peak_tree_rss_bytes']}字节，候选/原50CUDA allocated峰值{candidate['whole_worker_cuda_peaks']['allocated']}/{baseline['whole_worker_cuda_peaks']['allocated']}字节。缓存引用的唯一storage峰值{candidate['cache_referenced_storage_peak_bytes']}字节，包括已有条件，非纯新增显存。真实调用为原50音频/表情/姿态各3200，候选3216/3216/1600，合计17632子模块调用。原Popen8阶段关闭和最终空Job/checked close通过，参数/buffer原完整encoder SHA不变、grad=None、更新0。

两次结果仍来自四条已见训练片段。下一项先完成开放val输入与时间对齐审查，再冻结训练片段之外的开发评价协议。当前只读取输入manifest：train {inventory['train_clip_count']}片、val {inventory['val_clip_count']}片，片段ID交集{len(inventory['train_val_clip_id_overlap'])}；val音频manifest有{inventory['val_audio_sample_count']}窗，train/val统计manifest文件SHA相同。未解码val缓存数组、原GT或任何生成/封存输出，未准备val bank，未审完此前val选模历史，不能称为未见测试或正式泛化验证。

作者自检，independent_review=false；1829份旧原件raw SHA/id5不变。默认RK4/50，quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET，完整梯度科学完成0/2、训练NO_GO。正式论文正文未改。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[真实第二种子结果](../../{NS}/actual_outcome_v1.json)、[第二种子全质量](../../{NS}/quality_metrics_v1.json)、[作者复算](../../{NS}/actual_self_review_v1.json)、[两种子汇总](../../{NS}/two_seed_summary_v1.json)、[开放val输入元数据清点](../../{NS}/open_validation_input_inventory_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E257反向顺序复现**：'+brief+'见[R099](records/2026-10-13-branch-second-seed-replication.md)。\n\n- [x] P1 固定分支候选完成第二种子反向顺序完整链、parent case整数QPC端点、30行复算及两种子汇总图；只清点开放val输入元数据，未读封存输出，默认50/训练NO_GO。')
    table('paper-workbench/experiments.md','| E-257 | 第二种子反向顺序分支复现 | seed244123候选→原50；worker AST不变/四片/16窗；补parent QPC端点 | 采样成本减24.68%，parent case减21.28%；两种子表达逐位保持、合并手臂+0.158%，手指jerk约+1.05%；关闭通过 | [R099](records/2026-10-13-branch-second-seed-replication.md)、[summary](../'+NS+'/two_seed_summary_v1.json) | 两配对开发描述；种子/顺序共同变化，无CI/正式非劣 | 复现和汇总完成；下一项开放val输入/对齐审查，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-099 | 2026-10-13 | [第二种子反向顺序复现与汇总](2026-10-13-branch-second-seed-replication.md) | E-257；D-210 | 成本收益复现、全表达保持、姿态代价保留；仅开发证据，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-210：保留分支候选，转向开放val输入审查\n\n'+brief+' 不由两次不同种子/顺序宣称偏差已消除或总体非劣。下一项先核对train/val来源、输入缓存身份、统计与时间对齐，再准备冻结开发评价；不读封存输出、不改默认或候选、不启动训练。见[R099](records/2026-10-13-branch-second-seed-replication.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E257反向顺序复现**：'+brief+'见[当前记录]('+RECORD+')。')
    spec=importlib.util.spec_from_file_location('e257_runner',ROOT/'assets/probe_e257_second_seed_v1.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    design=dict(status='PROPOSED_CPU_OPEN_VAL_INPUT_AUDIT',input_inventory_binding=runtime.snapshot(NS+'/open_validation_input_inventory_v1.json')['binding'],scope='input manifests/cache custody and raw-source time alignment only; no generated or sealed outputs',
        checks=['train/val clip identities and source/window ranges','audio cache motion ID and sample count','principal141/channel convention and original training stats','four-speaker source lengths and raw BVH/face/audio timestamp alignment','previous validation selection history and evaluation identity'],
        validation_bank_prepared=False,GPU_execution_ready=False,authority_issued=False,formal_margin='NOT_SET',optimizer_updates=0,training_admission='NO_GO')
    runtime.save('next_open_val_input_audit_v1.json',design)
    print(json.dumps(dict(status='DOCUMENTED_E257_REPLICATION',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e257_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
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
