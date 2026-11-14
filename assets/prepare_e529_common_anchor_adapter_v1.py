# -*- coding: utf-8 -*-
"""Owned CPU data/dependency review and unexecuted two-case E521 JVP adapter."""
from pathlib import Path
import ast, importlib, json, os, subprocess, sys, time, uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets import audit_e526_saved_first_triplet_v1 as a

NS='logs/e529_common_anchor_direction00_adapter_20261020';OUT=ROOT/NS
SOURCE='assets/prepare_e529_common_anchor_adapter_v1.py'
ADAPTER='assets/common_anchor_direction00_e529_v1.py'
BASE_ADAPTER='assets/same_point_direction00_jvp_e502_v1.py'
SCOPE='logs/e528_two_case_finite_contract_20261020_r2/next_CPU_common_anchor_one_direction_preparation_scope_v1.json'


def bind(path):return p.c.snapshot(path)['binding']


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
    p.c.require(len(raw)<24<<20,'Bounded CPU preparation artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def worker():
    p.c.framework_free();began=time.monotonic();plan=p.read(NS+'/CPU_plan_v1.json');token=p.read(NS+'/CPU_consumed_v1.json')
    p.c.require(os.getppid()==token['parent_pid'] and os.environ.get('E529_NONCE')==token['nonce']
        and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Actual isolated CPU preparation identity')
    for b in plan['bindings']:p.binding_check(b)
    forbidden={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    def audit(event,args):
        p.c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU child or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p.c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No checkpoint or parameter map reads')
    sys.addaudithook(audit)
    original=p.read(plan['E525_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(original['platform_binding']['path'])['actual_metadata'],p.c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np, torch, psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    p.c.require(os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.flags.isolated==sys.flags.no_site==1,'Isolated CPU environment')
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        p.c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists()
            and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),
            'CPU90s/2GiB/no model/no CUDA/STOP')
    def archive(binding):
        p.binding_check(binding,budget)
        with np.load(ROOT/binding['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    oldbank=archive(plan['Scott_bank_binding']);valbank=archive(plan['Wayne_bank_binding'])
    keys=('mel','hubert','speaker');stats=('aa_mean','aa_std','face_mean','face_std')
    generation={k:oldbank[k][:1,:4].copy() for k in keys};generation.update({k:oldbank[k].copy() for k in stats})
    scoring={k:oldbank[k].copy() for k in stats};scoring['gt_normalized']=oldbank['gt_normalized'][:1,:64].copy()
    p.c.require(set(generation)==set(keys+stats) and scoring['gt_normalized'].shape==(1,64,192),'Seven genuine Scott generation fields, separate scoring GT')
    for name,data in (('Scott_generation_inputs_v1.npz',generation),('Scott_scoring_only_GT_v1.npz',scoring)):
        with (OUT/name).open('xb') as f:np.savez_compressed(f,**data);f.flush();os.fsync(f.fileno())
    split=[bind(NS+'/'+x) for x in ('Scott_generation_inputs_v1.npz','Scott_scoring_only_GT_v1.npz')]
    wayne_gen=archive(original['generation_inputs_binding']);wayne_score=archive(original['scoring_only_inputs_binding'])
    from types import SimpleNamespace
    from assets.run_v5_rollout_stage0 import case_features
    config=p.read(plan['config_binding']['path']);opt=SimpleNamespace(**config)
    def same(left,right):
        if isinstance(left,torch.Tensor):return isinstance(right,torch.Tensor) and left.dtype==right.dtype and torch.equal(left,right)
        if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
        if isinstance(left,list):return len(left)==len(right) and all(same(x,y) for x,y in zip(left,right))
        return left==right
    for bank,new,case in ((oldbank,generation,plan['Scott_case']),(valbank,wayne_gen,original['case'])):
        p.c.require(same(case_features(bank,case,opt,'cpu'),case_features(new,case,opt,'cpu')),'Original case_features unchanged by generation/GT split')
    from assets.saved_output_proxy_e433_v1 import validate_capture
    captured=archive(plan['historical_direction0_capture_binding'])
    primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')};tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
    validate_capture(np,captured,primal,p.c.require)
    references=[]
    for b in plan['E521_output_bindings']:
        raw=archive(b);reference={k[len('fixed_candidate_'):]:v for k,v in raw.items()}
        error=None
        try:validate_capture(np,captured,reference,p.c.require)
        except RuntimeError as exc:error=str(exc)
        p.c.require(error=='Every anchor array byte preserved','Historical E346 JVP rejected for each actual E521 primal')
        references.append(reference)
    protocol=p.read(original['original_runtime_protocol_binding']['path'])
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.cross_clip_contract_e523_v1 import profile_output
    template=p.read(original['physical_template_binding']['path']);joint=p.read(plan['joint_contract_binding']['path'])
    contexts=[]
    for i,(raw,score,case) in enumerate(zip(references,(scoring,wayne_score),joint['cases'])):
        metrics,native=profile_output(np,torch,raw['committed'],score,budget,p.c.require)
        saved=p.read(case['saved_native_values_binding']['path'])
        expected=saved['native']['profiles']['fixed_candidate'] if i==0 else saved['native_profile']
        p.c.require(native==expected,'All173 actual E521 native values reproduced per case')
        caps={r['metric']:r['cap'] for r in case['native173']};rows=[]
        static=('metric','kind','group','group_indices','component','support','committed_endpoints','stencils','scope','span','amplitude_kind','extreme')
        for old in template['native173_original_direct_guards']:
            key=old['metric'];row={k:old[k] for k in static if k in old}
            row.update(original_native_cap=caps[key],current_value=native[key],currently_passed=native[key]<=caps[key],
                current_parameter_derivative_available=False,scientific_tolerance=0)
            if row['kind']=='native_absolute_amplitude_error':
                start,stop=row['span'];part=metrics['full_unit_amplitude'] if stop-start==60 else metrics['amplitude']
                select=lambda side:part[side] if stop-start==60 else next(x for x in part[side] if (x['start'],x['stop'])==(start,stop))
                value=select('prediction')[row['amplitude_kind']][row['group']];target=select('target')[row['amplitude_kind']][row['group']]
                row.update(current_amplitude=value,target_amplitude=target,current_abs_sign=1 if value>target else -1 if value<target else 0)
            elif row['kind']=='native_absolute_face_extreme_error':
                row['target_extreme']=metrics['face_range']['target'][row['group']][row['extreme']]
            rows.append(row)
        context=save(('Scott' if i==0 else 'Wayne')+'_E521_native_expression_context_v1.json',dict(case_id=case['case_id'],
            native_guard_rows=rows,source_contract_binding=plan['joint_contract_binding'],case_GT_binding=split[1] if i==0 else original['scoring_only_inputs_binding'],
            actual_point='fixed_E521',old_derivatives_or_targets_transferred=False,current_derivatives_acquired=False))
        contexts.append(context)
    for b in plan['bindings']:p.binding_check(b,budget)
    budget();save('CPU_worker_review_v1.json',dict(status='PASS_E529_REAL_TWO_CASE_CPU_INPUTS_AND_PRIMAL_CONTEXT',
        Scott_generation_binding=split[0],Scott_scoring_binding=split[1],case_context_bindings=contexts,
        feature_routes_exact=2,native_metrics_exact=346,actual_E521_primal_arrays_read=26,
        initial_empty_prefix_dtype='float32',computed_output_and_generated_prefix_dtype='float64',
        historical_JVP_validated_against_its_own_primal=True,historical_JVP_rejected_for_both_E521_cases=True,
        no_model_imported=True,no_CUDA_initialized=True,no_autograd_calls=True,CPU_seconds=time.monotonic()-began,
        CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0))


def owned(plan_binding):
    qpc,unused,closer,support=p.c.helpers();env=p.read('logs/e524_first_triplet_executor_20261020/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding))
    def budget():
        p.c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU owner110s/STOP')
        if job is not None:
            members=job.members();p.c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU child/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E529_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.c.require(proc.returncode==0,'Actual CPU input/context worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.closed(cleanup));save('CPU_owned_outcome_v1.json',dict(errors=errors,resources_closed=closed,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    p.c.require(not errors and closed,'CPU preflight and original native resource closure')


def build_adapter(design_binding):
    text=(ROOT/BASE_ADAPTER).read_text('utf8').replace('E470','E521')
    line=next(x for x in text.splitlines() if x.startswith('DESIGN_BINDING = '))
    text=text.replace(line,'DESIGN_BINDING = '+repr(design_binding),1)
    changes=[('def load_reference(*, root, np, require):','def load_reference(*, root, np, require, case_id):'),
        ("raw = bound_bytes(root, contract['fixed_primal_reference_binding'], require)","selected = [x for x in contract['case_specs'] if x['case_id'] == case_id]\n    require(len(selected) == 1, 'Exactly one fixed case reference')\n    raw = bound_bytes(root, selected[0]['fixed_primal_reference_binding'], require)"),
        ('def run_same_point_direction(*, root, model, sampler, features, primal_state, unit_parameter_direction,','def run_same_point_direction(*, root, case_id, model, sampler, features, primal_state, unit_parameter_direction,'),
        ("construction == expected and construction['coefficient_binding'] == contract['candidate_binding']","construction == expected"),
        ("require(seed == protocol['seed'] == protocol['case']['seed'], 'Same original source and sampling seeds')", "selected = [x for x in contract['case_specs'] if x['case_id'] == case_id]\n    require(len(selected) == 1 and seed == selected[0]['seed'], 'Same fixed case and per-window sampling seeds')"),
        ('archived = load_reference(root=root, np=np, require=require)','archived = load_reference(root=root, np=np, require=require, case_id=case_id)'),
        ("versions = {k: v._version for k, v in primal_state.items()}","require(nested_tensor_hash(primal_state, torch, check=budget) == contract['fixed_point_state_hash'], 'Complete same E521 primal state before duals')\n    versions = {k: v._version for k, v in primal_state.items()}"),
        ("    budget()\n    return dict(primal=captured[0]", "    require(nested_tensor_hash(primal_state, torch, check=budget) == contract['fixed_point_state_hash'], 'Complete same E521 primal state after duals')\n    budget()\n    return dict(primal=captured[0]")]
    for before,after in changes:
        p.c.require(text.count(before)==1,'One explicit adapter change: '+before[:55]);text=text.replace(before,after,1)
    compile(text,ADAPTER,'exec')
    with (ROOT/ADAPTER).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    return changes


def main():
    p.c.framework_free();p.c.require(not OUT.exists() and not (ROOT/ADAPTER).exists(),'Fresh E529 preparation');OUT.mkdir()
    scope=p.read(SCOPE)
    for b in scope['input_bindings']:p.binding_check(b)
    original=p.read(p.NS+'/execution_plan_v1.json');protocol=p.read(original['original_runtime_protocol_binding']['path'])
    catalog=p.read(original['direction_catalog_binding']['path']);old_design=p.read('logs/e502_existing_direction00_preparation_20261020/one_same_point_direction00_JVP_design_v1.json')
    oldbank=next(r['binding'] for r in protocol['materials'] if r['role']=='bank')
    config=next(r['binding'] for r in protocol['materials'] if r['role']=='config')
    outputs=[bind('logs/e521_fixed_reserve_candidate_20261020/finite_point_outputs_v1.npz'),p.require_phase_closed('E521_GPU')['raw_binding']]
    paths=[SOURCE,BASE_ADAPTER,'assets/fixed_triplet_state_e524_v1.py','assets/run_v5_rollout_stage0.py',
        'assets/saved_output_proxy_e433_v1.py','assets/cross_clip_contract_e523_v1.py','assets/directional_response_forward_ad_e417_v1.py']
    bindings=scope['input_bindings']+[bind(SCOPE),bind(p.NS+'/execution_plan_v1.json')]+[bind(x) for x in paths]
    bindings += [oldbank,config,original['generation_inputs_binding'],original['scoring_only_inputs_binding'],
        catalog['directions'][0]['JVP_capture_binding']]+outputs
    val=bind('bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/inputs.npz');bindings.append(val)
    plan=dict(bindings=bindings,E525_plan_binding=bind(p.NS+'/execution_plan_v1.json'),Scott_bank_binding=oldbank,
        Wayne_bank_binding=val,config_binding=config,Scott_case=protocol['case'],E521_output_bindings=outputs,
        joint_contract_binding=scope['input_bindings'][0],historical_direction0_capture_binding=catalog['directions'][0]['JVP_capture_binding'],
        blocked_parameter_paths=original['blocked_parameter_paths'])
    pb=save('CPU_plan_v1.json',plan);owned(pb);worker_review=p.read(NS+'/CPU_worker_review_v1.json')
    case_ids=[protocol['case']['case_id'],original['case']['case_id']]
    specs=[dict(case_id=cid,seed=144123,fixed_primal_reference_binding=raw,generation_inputs_binding=gen,scoring_only_inputs_binding=score,
        native_expression_context_binding=context,condition_case=case) for cid,raw,gen,score,context,case in zip(case_ids,outputs,
        [worker_review['Scott_generation_binding'],original['generation_inputs_binding']],
        [worker_review['Scott_scoring_binding'],original['scoring_only_inputs_binding']],worker_review['case_context_bindings'],[protocol['case'],original['case']])]
    design=dict(status='CPU_ADAPTER_DESIGN_TWO_CASES_SAME_E521_EXISTING_DIRECTION00',case_specs=specs,existing_direction_index=0,
        existing_sign=1,existing_direction=catalog['directions'][0],normalized_direction_named_digest=old_design['normalized_direction_named_digest'],
        catalog_binding=original['direction_catalog_binding'],original_execution_plan_binding=bind(p.NS+'/execution_plan_v1.json'),
        fixed_parameter_construction_binding=bind('logs/e521_fixed_reserve_candidate_20261020/fixed_parameter_construction_receipt_v1.json'),
        fixed_point_state_hash=original['expected_point_state_hashes']['fixed_E521'],candidate_binding=original['correction_coefficient_binding'],
        original_fixed_state_constructor_binding=bind('assets/fixed_triplet_state_e524_v1.py'),
        execution_budget=dict(single_full_rollout_JVP=1,maximum_new_unique_parameter_points=0,per_case_field_counts=dict.fromkeys(('joint','audio','expression','gesture'),800),
            proposed_total_owner_seconds=2100,GPU_work_seconds_each=780,GPU_watchdog_seconds_each=810,
            CPU_work_seconds_each=120,CPU_watchdog_seconds_each=150,cleanup_and_independent_reserve_seconds=150,
            minimum_free_VRAM_MiB=10240,minimum_available_host_bytes=16<<30,GPU_allocated_cap_bytes=6<<30,worker_host_cap_bytes=8<<30),
        historical_E470_direction0_actual_cost_binding=bind('logs/e503_same_point_direction00_20261020/GPU_worker_result_v1.json'),
        E521_ordinary_forward_actual_cost_binding=bind(p.NS+'/E521_GPU/GPU_worker_result_v1.json'),
        actual_E521_JVP_runtime_or_operator_coverage=False,actual_execution_entry_ready=False,
        no_finite_parameter_point_no_solve_no_training=True,no_automatic_other_cases_or23_directions=True)
    db=save('two_case_same_E521_direction00_design_v1.json',design);changes=build_adapter(db)
    oldtree=ast.parse((ROOT/BASE_ADAPTER).read_bytes());newtree=ast.parse((ROOT/ADAPTER).read_bytes())
    find=lambda tree,name:next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    for name in ('stream_existing_direction','validate_capture','ConstantNoiseGuard','constant_time_features'):
        # E470→E521 only changes diagnostic strings; compare after the same textual substitution.
        same_old=ast.parse((ROOT/BASE_ADAPTER).read_text('utf8').replace('E470','E521'))
        p.c.require(ast.dump(find(same_old,name))==ast.dump(find(newtree,name)),'Preserved real '+name+' AST')
    for name in ('run_stage0_rollout','isolated_model_state','ActualFloat64Field','capture_dual_rollout'):
        calls=lambda tree:[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
        p.c.require(calls(oldtree)==calls(newtree),'Original full history forward AD call preserved: '+name)
    module=importlib.import_module('assets.common_anchor_direction00_e529_v1');p.c.framework_free();module.design(ROOT,p.c.require)
    save('source_adapter_review_v1.json',dict(status='PASS_E529_UNEXECUTED_TWO_CASE_ADAPTER_AST',design_binding=db,adapter_binding=bind(ADAPTER),
        explicit_changes=[dict(before=x,after=y) for x,y in changes],original_RK4_history_noise_time_capture_preserved=True,
        full_E521_state_hash_before_after_duals_required=True,no_model_or_framework_work_on_import=True,
        actual_operator_coverage=False,actual_execution_entry_ready=False))
    save('next_CPU_owned_two_case_JVP_pipeline_scope_v1.json',dict(status='CPU_WIRE_OWNED_TWO_CASE_E521_JVP_AND_CASE_LOCAL_REVIEW',
        input_bindings=[db,bind(ADAPTER),bind(NS+'/CPU_worker_review_v1.json'),bind(NS+'/CPU_owned_outcome_v1.json'),scope['input_bindings'][0]],
        scope='Build two GPU/two CPU owned phases at shared2100s for existing direction0; use exact E521 constructor and each separated condition. Adapt current-point output-geometry/analytic CPU response review to case-local contexts, recompute caps/support/OR, preserve both signs and tie sets, then independent readback. Run real saved historical analytic replay only in CPU preparation; never attach historical tangents to E521. Verify actual STOP/deadline and handles before any resource-gated future GPU entry.',
        current_executable_GPU_entry=False,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
        no_automatic_training_or_other_directions=True))
    report=['# E529：共同E521方向0适配器与两案例输入', '',
        '**已在CPU准备方向0的共同参数点适配器，并完成两案例原始输入/评分复核；尚未启动JVP，也尚无可启动的GPU总执行器。**', '',
        'Scott生成输入分离为7个真实字段（Mel、HuBERT、speaker及四组统计）；原缓存没有audio字段，没有补造。Wayne沿用已分离的8字段生成输入。评分GT各自分文件，原case_features路由逐张量完全一致。', '',
        '读取两案例各13个真实E521输出，重算全部346项原生指标逐项精确一致。按各自GT、幅度/极值目标、当前绝对值分支和cap生成CPU表达式上下文；没有把Scott目标值移到Wayne。真实旧E346方向0捕获先通过自身原始检查，再分别被两个E521参考拒绝。', '',
        '新适配器沿用现有方向0归一化流式读取与全SHA/命名摘要验证，保留完整RK4/50、噪声常量、时间特征、四窗生成历史及双数先拆后detach的AST。新入口显式绑定case_id、各自26份参考数组以及共同E521构造和完整状态摘要；初始前缀Float32，其余计算轨迹Float64。CPU源码审核不等于GPU算子覆盖。', '',
        '拟预算为同一2100秒owner，两GPU阶段各780秒工作/810秒watchdog，两CPU各120/150秒，末尾150秒清理及独立复核；watchdog总额2070秒。维持10GiB空闲显存、16GiB可用主存门槛。历史E470方向0总GPU约246.843秒，E521普通前向GPU约344.703秒；两者只提供成本依据，未把新E521 JVP时间当成实测。', '',
        '下一步只CPU接完整两GPU/两CPU执行器、逐案例响应复核与真实停止验收，再判断能否启动这一次方向采集。无新方向、有限参数点、系数求解、训练、其他7案例或23方向自动批次。', '',
        '[固定设计](two_case_same_E521_direction00_design_v1.json) · [真实CPU输入与上下文复核](CPU_worker_review_v1.json) · [源码审核](source_adapter_review_v1.json) · [下一CPU范围](next_CPU_owned_two_case_JVP_pipeline_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    print(json.dumps(dict(status='PASS_E529_CPU_ADAPTER_AND_TWO_CASE_INPUTS',new_GPU_calls=0,native_metrics_exact=346,actual_GPU_entry_ready=False)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    else:main()
