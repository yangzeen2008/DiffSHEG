"""Independently admit CPU preparation; keep the prospective GPU task unconsumed."""
from pathlib import Path
from fractions import Fraction as F
import json,math,struct,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e568_retained_Scott_pipeline_v1 as p
from assets import retained_Scott_runtime_e568_v1 as runtime
from assets import build_e568_retained_Scott_pipeline_v1 as builder
from assets.derive_e568_preparation_v1 import derive
SOURCE='assets/finalize_e568_retained_Scott_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    c=p.c;c.framework_free();c.require(not runtime.OUT.exists(),'Unique future E569 actual reference/JVP task remains unconsumed')
    done=p.read(p.NS+'/CPU_preparation_completion_v1.json')
    for k in ('prepared_plan_binding','independent_preflight_binding','CPU_preparation_plan_binding'):c.require(p.bind(done[k]['path'])==done[k],'Frozen CPU preparation completion')
    plan=p.read(done['prepared_plan_binding']['path']);scope=p.read(p.PREV+'/next_CPU_retained_Scott_pipeline_preparation_scope_v1.json')
    for b in scope['input_bindings']:c.require(p.bind(b['path'])==b,'Original CPU preparation scope bindings')
    design=p.read(scope['input_bindings'][0]['path']);formula=p.read(scope['input_bindings'][1]['path']);maps=[formula['source_map_row'],formula['reference_only_Wayne_map_row']]
    c.require(plan['source_gradient_rows']==[maps[0]] and plan['reference_gradient_rows']==maps and plan['normalizer']==formula['positive_frozen_Float64_normalizer']
        and plan['current_direction_role']=='current_retained_Scott_native4_negative_gradient','One actual source candidate; two reference maps')
    c.require(runtime.ORDER==['REFERENCE_CPU','Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU'] and runtime.WORK==design['prospective_pipeline']['worker_seconds']
        and runtime.WATCH==design['prospective_pipeline']['watchdog_seconds'] and sum(runtime.WATCH.values())+300==2670 and plan['owner_seconds']==3600,'Reference-first clock/budgets/reserves match original design')
    cb=p.bind(plan['current_gradient_contract_binding']['path'])
    texts={p.ADAPTER:builder.build_adapter(cb),p.RUNTIME:builder.build_runtime(),p.TARGET:builder.build_worker(),p.SUPPORT:builder.build_support(),builder.PREFLIGHT:builder.build_preflight()}
    p.check_sources(cb,texts);c.require((ROOT/p.SOURCE).read_text('utf8')==derive(),'Source derivation reproducible, including unchanged full executed JVP body')
    prefix=p.read(p.NS+'/actual_current_gradient_prefix_arithmetic_v1.json')
    c.require(prefix['coordinates']==262144 and prefix['bytes_read']==4194304 and prefix['prefix_only'] and not prefix['full_raw_SHA_and_named_verified']
        and prefix['original_handle_closed'] and len(prefix['exact_coordinate_checks'])==1536 and len(prefix['exact_division_checks'])==256,'Finite two-map prefix only, full reference not run')
    for row in prefix['exact_coordinate_checks']:
        q=lambda k:F(int(row[k]['numerator']),int(row[k]['denominator']))
        c.require(abs(q('exact_product')-q('expanded_product'))==q('difference'),'Independent exact product expansion sample')
    n=prefix['normalizer'];c.require(n==formula['positive_frozen_Float64_normalizer'],'Same frozen normalization')
    for row in prefix['exact_division_checks']:
        source=float.fromhex(row['source_hex']);seen=float.fromhex(row['direction_hex']);exact=-F(source)/F(n)
        c.require(F(row['exact_division'])==exact and seen==(-source)/n
            and (F(math.nextafter(seen,-math.inf))+F(seen))/2<=exact<=(F(seen)+F(math.nextafter(seen,math.inf)))/2,'Independent binary64 division midpoint sample')
    replay=p.read(p.NS+'/actual_two_case_analytic_replay_and_historical_native4_v1.json');prior=p.read(plan['prior_shared_review_binding']['path'])
    c.require(len(replay['cases'])==2 and all(x['rejected'] for x in replay['old_anchor_rejections'])
        and replay['self_reference_is_existing_direction1_not_new_negative_gradient'],'Historical direction1 only; reject other anchors')
    for i,(row,adj,label) in enumerate(zip(replay['cases'],replay['historical_native4_and_parameter_direction1_pairing'],('Scott','Wayne'))):
        c.require(row['native_signed_responses']==346 and row['physical_primitive_responses']==5985 and row['own13_current_arrays_exact']
            and adj['case_index']==i and adj['stable_case_parameter_reference']==prior['products'][label+'_d1'] and len(adj['native4_rows'])==2
            and abs(F(adj['actual_q_dot_JVP_exact'])-F(adj['stable_case_parameter_reference']))<=F(adj['self_numeric_limit']),'Both old native4 historical parameter adjoints')
    mixed=p.read(p.NS+'/actual_historical_mixed5_response_replay_v1.json');seed=p.read(plan['mixed5_seed_binding']['path']);packets=p.read(plan['mixed5_design_binding']['path'])['cases']
    c.require(mixed['historical_direction_index']==1 and not mixed['prospective_retained_direction_admitted']
        and len(mixed['cases'])==len(mixed['independent_raw_readback'])==2,'Actual historical mixed5 and independent raw replay, not new candidate response')
    for i,(row,ind,packet) in enumerate(zip(mixed['cases'],mixed['independent_raw_readback'],packets)):
        c.require(row['case_index']==ind['case_index']==i and row['case_id']==ind['case_id']==packet['case_id'] and len(row['primitive_rows'])==(2,3)[i]
            and row['actual_q_dot_JVP_exact']==ind['actual_q_dot_JVP_exact']==seed['cases'][i]['composite_JVP_pairs'][1]['output_AD_exact_product']
            and ind['independent_full_raw_readback'] and row['exact_proof_projection']==ind['exact_proof_projection'],'Historical actual output products equal admitted E565 original archive pairings')
        c.require(F(row['weighted_primitive_response_exact'])==-F(row['rounded_proof_projection']) and F(row['proof_rounding_residual_exact'])==F(row['exact_proof_projection'])-F(row['rounded_proof_projection'])
            and abs(F(row['actual_q_dot_JVP_exact'])-F(row['weighted_primitive_response_exact']))<=F(row['total_agreement_limit']),'Signed Float64-weighted response and separate original proof projection')
    total=sum((F(r['actual_q_dot_JVP_exact']) for r in mixed['cases']),F(0));exact=sum((F(r['exact_proof_projection']) for r in mixed['cases']),F(0))
    c.require(str(total)==mixed['combined']['actual_joint_q_dot_JVP_exact']==seed['combined_JVP_pairs'][1]['output_AD_exact_product']
        and exact==0 and mixed['combined']['exact_proof_projection']=='0' and not mixed['combined']['output_response_exceeds_original_agreement_scale'],'Original four-column annihilation not promoted by tiny rounding residue')
    boundary=p.read(p.NS+'/actual_GPU_startup_postcheck_and_denied_set_v1.json');denied=set(plan['GPU_forbidden_scoring_and_old_outputs']);allowed=set(plan['allowed_GPU_binary_inputs'])
    c.require(boundary['all_declared_CPU_only_paths_denied'] and {r['path'] for r in boundary['denied_opens']}==denied and not denied&allowed
        and set(design['GPU_input_policy']['CPU_only_or_GPU_denied_paths'])<=denied and not boundary['large_parameter_or_checkpoint_content_read'],'All exact production allow/deny paths tested')
    c.require(maps[0]['binding']['path'] in allowed and maps[1]['binding']['path'] in denied and maps[1]['binding']['path'] not in allowed
        and {plan[k]['path'] for k in ('native4_array_binding','mixed5_array_binding','mixed5_seed_binding','mixed5_design_binding')}<=denied,'Only Scott direction map at GPU; Wayne reference and both seed families CPU only')
    exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        out=p.read(p.NS+'/'+phase+'_owned_outcome_v1.json');c.require(not out['errors'] and out['resources_closed'] and runtime.closed(out['owned_cleanup']),'Original tested process/Job/physical handle closure')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(p.not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for mode,condition in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        row=p.read(p.NS+'/'+mode+'_guard_result_v1.json');token=p.read(p.NS+'/'+mode+'_guard_token_v1.json')
        c.require(row['condition']==condition and token['descriptor']['owner_deadline_ns']-token['descriptor']['owner_start_ns']==3600*10**9,'Real cross-process original3600s guard')
    for b in plan['parent_integrity_bindings']:c.require(p.bind(b['path'])==b,'Parent original scientific sources/data/protection bindings')
    for row in maps:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Both original maps unchanged')
    next_binding=p.bind(p.NS+'/next_reference_first_two_case_GPU_scope_v1.json')
    independent=p.save('independent_delivery_readback_v1.json',dict(status='PASS_E568_SINGLE_SOURCE_TWO_REFERENCE_CPU_PIPELINE',prepared_plan_binding=done['prepared_plan_binding'],
        actual_prefix_bytes=4194304,exact_product_samples=1536,exact_division_midpoint_samples=256,historical_old_native_terms=4,historical_mixed_terms=5,
        historical_mixed_products_match_admitted_E565=True,independent_original_array_reductions_passed=True,production_startup_postcheck_reads=boundary['startup_and_postcheck_binding_count'],
        denied_paths=len(denied),original_process_exit_facts=exits,original_RK4_full_history_body_AST_preserved=True,actual3600s_shared_STOP_and_deadline_passed=True,
        prospective_direction_response_unknown=True,full_reference_and_GPU_task_unconsumed=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0))
    report=['# E568：保留Scott单图响应执行器CPU准备完成','',
        '**执行器已实现并通过真实历史数据的CPU预检。下一次可在资源达标后执行唯一E569：完整双图CPU参考，再沿同一Scott旧图负归一化方向分别测Scott和Wayne的JVP。无需新参数回传。**','',
        '本轮未运行模型、GPU、AD或完整参数图参考，未生成完整方向或参数点。历史方向1的成功回放只验证执行器和检查路径，不是新方向的响应证据。','',
        '## 实际验证','',
        '- 单源数学配方为`d=-gScott/n`。只读两张原图各262144个坐标，合计4,194,304字节；1536个稳定乘积展开和256个独立有理数除法中点检查通过。未把Wayne图相加；Wayne仅供未来CPU伴随参考。',
        '- 原网络RK4/50、噪声、完整生成20帧历史、前向AD及状态恢复执行体AST保持。两例13原始数组逐字节相符，346项正反原生和5985物理历史响应重算一致；其他旧锚点被拒绝。',
        '- 两例旧native4各两项及E557历史参数伴随通过。新mixed5五项由独立解析几何重新计算，完整余切与已准入数组逐字节相符；自身/联合精确配对与E565原方向1一致。',
        '- 新增不依赖Torch的原始数组读回路径：重新计算实际余切与切向内积、五项原生/物理配对、原精确证据投影和Float64权重投影。历史原证据投影严格为0，舍入残差没有当成新信息。',
        '- 生产GPU读取边界通过：{}项实际启动/末尾小文件校验、全部{}条禁读路径、{}个大输入零载荷打开与身份检查。GPU只读Scott候选图；Wayne参考图、两类输出种子和自身GT评分留在CPU。'.format(boundary['startup_and_postcheck_binding_count'],len(denied),boundary['large_input_open_permissions_checked']),
        '- 真实跨进程3600秒描述的STOP/截止机制通过；4组CPU测试的原进程、Job和物理句柄已关闭，独立确认退出。','',
        '## 下一次唯一实测','',
        '先完整读取原两图2,496,675,584字节，核验原始/命名摘要、EOF和身份；冻结实际舍入方向摘要、两案例各自`g_case·d`、范数和原norm/cross复核。Scott自身参考须明确为负后才启动GPU；不得使用理论负平方根替代。GPU仅临时物化Scott方向，两个案例复现同一摘要。',
        '每例核对旧native4自身伴随，再分别测新mixed5的2/3项及联合响应，并保留全部173指标、42别名、5985物理量/11970侧界、1440下限、原局部约束、7OR及13680备选。独立重读实际输出数组后才准入。',
        '新目标的原精确正权重投影与Float64舍入权重投影分别记录。原一致性尺度及声明的保守输出余切配对预算均在实测前固定；预算不是真实导数误差界，不因数据更改阈值。',
        '一次共享3600秒owner；完整参考420秒，每例GPU780秒、CPU120秒，独立读回与清理各150秒预留。空闲显存≥10240MiB、可用主存与磁盘各≥16GiB，资源不足不消费任务。下次继续时达标直接执行，无需再次询问时长。',
        '不新参数回传、不新输出AD、不求系数、不生成有限点或训练、不自动重试或遍历其他候选。如果唯一候选没有可分辨的新目标响应，停止该复用分支再评估成本。','',
        '**当前质量仍Scott173/173、Wayne75/173；新方向目标响应与有限质量改善尚未测得。**','',
        '[独立交付复核](independent_delivery_readback_v1.json) · [真实历史mixed5回放](actual_historical_mixed5_response_replay_v1.json) · [准备完成](CPU_preparation_completion_v1.json) · [唯一下一实测范围](next_reference_first_two_case_GPU_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E568单源Scott响应执行器CPU预检通过**：原双图前缀1536乘积/256除法、两例完整历史/旧native4伴随及新mixed5五项和独立原数组配对通过；GPU只读Scott、Wayne参考留CPU，3600秒STOP/截止及4原资源闭。0模型/GPU/AD/完整方向，质量173/75保持；下一资源达标唯一E569完整参考及2JVP。见[执行准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E568单源Scott响应执行器CPU预检通过' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';c.require(b'| E-568 |' not in raw and raw.count(b'| E-567 |')==1,'Fresh stage ledger row')
    row=('| E-568 | 保留Scott单源响应执行器CPU准备 | 双旧图参考/单图方向、旧native4与新mixed5分离、原数组独立读回 | 1536乘积/256除法/两例历史回放/生产边界/3600秒资源闭通过；0GPU/AD | [执行准备](../'+p.NS+'/result_summary_zh.md) | 新方向目标响应/有限质量未知，质量173/75保持 | 下一资源达标唯一E569完整参考和2JVP，无新VJP |')
    path.write_bytes(raw.replace(b'| E-567 |',(row+nl).encode('utf8')+b'| E-567 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    sources=[SOURCE,p.SOURCE,'assets/build_e568_retained_Scott_pipeline_v1.py','assets/derive_e568_preparation_v1.py','assets/retained_Scott_reference_e568_v1.py',builder.ADAPTER,builder.RUNTIME,builder.TARGET,builder.SUPPORT,builder.PREFLIGHT]
    diff=command(['git','diff','--check','--']+DOCS+sources);c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted(p.OUT.rglob('*')) if x.is_file()]+sources+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E568_RETAINED_SCOTT_CPU_PIPELINE_PREPARATION_DELIVERED',bindings=[p.bind(x) for x in files],
        prepared_plan_binding=done['prepared_plan_binding'],preflight_binding=done['independent_preflight_binding'],independent_delivery_binding=independent,next_scope_binding=next_binding,
        original_process_exit_facts=exits,all_original_CPU_resources_closed=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,
        actual_new_JVP_runtime_exercised=False,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E568_DELIVERY',ready_for_later_E569=True,new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
