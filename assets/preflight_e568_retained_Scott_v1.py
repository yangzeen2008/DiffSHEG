"""Real saved-record/no-AD CPU acceptance and production read-path replay."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e568_retained_Scott_pipeline_preparation_20261020';OUT=ROOT/NS
read=lambda p:json.loads((ROOT/p).read_bytes())
bind=lambda p:c.snapshot(p)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def arm(prefix):
    c.framework_free();token=read(NS+'/'+prefix+'_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E568_NONCE')==token['nonce'],'Original CPU preparation child')
    c.require(bind(token['plan_binding']['path'])==token['plan_binding'],'Frozen CPU preparation plan')
    cp=read(token['plan_binding']['path']);c.require(bind(cp['prepared_plan_binding']['path'])==cp['prepared_plan_binding'],'Frozen future plan')
    for b in cp['bindings']:c.require(bind(b['path'])==b,'Frozen actual replay input/source')
    return cp,read(cp['prepared_plan_binding']['path'])


def numeric_worker():
    cp,plan=arm('REPLAY_CPU');began=time.monotonic()
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary
    allowed=[b['path'] for b in cp['array_bindings']]+[r['binding']['path'] for r in plan['reference_gradient_rows']]
    binary(root=ROOT,inputs=allowed,outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p not in allowed],require=c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    from assets.retained_Scott_reference_e568_v1 import stream_reference,review_native4
    from assets.saved_direction_protection_e383_v2 import scipy_geometry
    from assets.current_point_response_e474_v1 import current_slopes,primitive_column
    from assets.retained_Scott_direction_e568_v1 import load_reference,validate_capture
    def budget():c.require(time.monotonic()-began<90 and 'torch' not in sys.modules,'CPU90s/no Torch/no AD')
    def arrays(b):
        c.require(bind(b['path'])==b,'Actual saved replay archive')
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    prefix=stream_reference(root=ROOT,np=np,rows=plan['reference_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer'],
        budget=budget,require=c.require,identity=c.identity,plain=c.plain,prefix_only=True)
    c.require(prefix['prefix_only'] and not prefix['full_raw_SHA_and_named_verified'] and prefix['coordinates']==262144 and prefix['original_handle_closed'],'Bounded actual coordinates only, not a new full direction or reference')
    save('actual_current_gradient_prefix_arithmetic_v1.json',prefix)
    joint=read(plan['joint_contract_binding']['path']);topology=read(plan['physical_template_binding']['path']);rules=read(plan['response_numeric_binding']['path'])
    historical=[];captures=[];responses=[]
    for i,(case,spec,replay) in enumerate(zip(joint['cases'],plan['case_specs'],cp['historical_cases'])):
        budget();captured=arrays(replay['capture_binding']);response=read(replay['response_binding']['path']);bank=arrays(spec['scoring_only_inputs_binding'])
        primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')};tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
        reference=load_reference(root=ROOT,np=np,require=c.require,case_id=case['case_id'])
        validate_capture(np=np,primal=primal,tangent=tangent,archived=reference,require=c.require)
        core=scipy_geometry(np,Rotation,captured['primal_committed'],captured['tangent_committed'],bank['gt_normalized'][:,:60].astype(np.float64),bank,budget,c.require)
        expressions,unused=current_slopes(np,core,read(spec['native_expression_context_binding']['path']),c.require)
        errors=[]
        for row in response['native_rows']:
            actual=expressions['slopes'][row['metric']]
            for value,key in zip(actual,('plus_derivative','minus_derivative')):
                error=abs(value-row[key]);c.require(error<=rules['slope_abs']+rules['slope_rel']*abs(value),'Actual historical signed native analytic replay');errors.append(error)
        values,derivatives=primitive_column(np,expressions,topology,c.require)
        for value,derivative,row in zip(values,derivatives,response['primitive_rows']):
            c.require(abs(value-row['value'])<=rules['value_abs']+rules['value_rel']*abs(row['value'])
                and abs(derivative-row['plus_derivative'])<=rules['slope_abs']+rules['slope_rel']*abs(derivative),'All real5985 historical primitive values/slopes')
        c.require(len(response['native_rows'])==173 and len(response['primitive_rows'])==5985 and len(response['physical_sides'])==11970
            and len(response['OR_alternatives'])==13680,'All saved historical response counts retained')
        historical.append(dict(case_id=case['case_id'],native_signed_responses=346,physical_primitive_responses=5985,
            maximum_native_abs_error=max(errors),own13_current_arrays_exact=True,actual_historical_direction_index=1,
            not_admission_of_prospective_new_direction=True))
        captures.append(captured);responses.append(response)
    # Exercise both new case checkers against actual old direction1, never a prospective target.
    prior=read(cp['historical_parameter_pairing_binding']['path'])
    keys=['Scott_d1','Wayne_d1']
    historical_reference=dict(case_adjoints=[prior['products'][k] for k in keys],
        case_arithmetic_allowances=[prior['arithmetic_allowances'][k] for k in keys])
    seed=read(plan['native4_seed_binding']['path']);packets=read(plan['native4_design_binding']['path'])['cases']
    q_arrays=arrays(plan['native4_array_binding']);extra=[]
    for i in range(2):
        extra.append(review_native4(np=np,captured=captures[i],q_arrays=q_arrays,seed=seed,packet=packets[i],
            response=responses[i],reference=historical_reference,numeric=plan['native4_numerical_rules'],require=c.require,case_index=i))
    from assets.retained_Scott_reference_e568_v1 import review_mixed5,combine_mixed5,independent_mixed5_readback
    mixed_arrays=arrays(plan['mixed5_array_binding']);mixed=[]
    for i in range(2):
        mixed.append(review_mixed5(np=np,captured=captures[i],q_arrays=mixed_arrays,seed=read(plan['mixed5_seed_binding']['path']),
            packet=read(plan['mixed5_design_binding']['path'])['cases'][i],response=responses[i],bank=arrays(plan['case_specs'][i]['scoring_only_inputs_binding']),
            numeric=plan['mixed5_numeric_rules'],proof=read(plan['mixed5_proof_binding']['path']),require=c.require,budget=budget,case_index=i))
    from assets.finalize_e400_composite_output_v1 import arrays as raw_arrays
    original_seed_arrays=raw_arrays(plan['mixed5_array_binding']['path']);independent=[]
    for i in range(2):
        detail=dict(responses[i],current_mixed5_response=mixed[i])
        independent.append(independent_mixed5_readback(raw=raw_arrays(cp['historical_cases'][i]['capture_binding']['path']),seed_arrays=original_seed_arrays,
            packet=read(plan['mixed5_design_binding']['path'])['cases'][i],detail=detail,proof=read(plan['mixed5_proof_binding']['path']),numeric=plan['mixed5_numeric_rules'],require=c.require,case_index=i))
    save('actual_historical_mixed5_response_replay_v1.json',dict(cases=mixed,combined=combine_mixed5(mixed,c.require),independent_raw_readback=independent,historical_direction_index=1,
        prospective_retained_direction_admitted=False,new_GPU_calls=0,new_AD_calls=0))
    old=arrays(cp['old_anchor_capture_binding']);rejected=[]
    for spec in plan['case_specs']:
        error=None
        try:validate_capture(np=np,primal={k[7:]:v for k,v in old.items() if k.startswith('primal_')},tangent={k[8:]:v for k,v in old.items() if k.startswith('tangent_')},
            archived=load_reference(root=ROOT,np=np,require=c.require,case_id=spec['case_id']),require=c.require)
        except (RuntimeError,ValueError,AssertionError) as exc:error=str(exc)
        c.require(error is not None,'Old parameter anchor must fail each current E521 reference');rejected.append(dict(case_id=spec['case_id'],rejected=True,error=error))
    budget();save('actual_two_case_analytic_replay_and_historical_native4_v1.json',dict(status='PASS_REAL_SAVED_TWO_CASE_ANALYTIC_RESPONSES_NO_AD',cases=historical,
        historical_native4_and_parameter_direction1_pairing=extra,actual_pairing_source_binding=cp['historical_parameter_pairing_binding'],
        self_reference_is_existing_direction1_not_new_negative_gradient=True,old_anchor_rejections=rejected,
        no_new_direction_response_admitted=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))


def boundary_worker():
    cp,plan=arm('BOUNDARY_CPU');began=time.monotonic()
    from assets.strict_gpu_input_audit_e533_v1 import install
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary
    split=install(plan,ROOT,c.require)
    binary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[NS+'/unused_GPU_policy_output_v1.npz'],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=c.require)
    reads=split['GPU_startup_binding_checks']+plan['GPU_input_bindings']+[r['binding'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    reads += [s['fixed_primal_reference_binding'] for s in plan['case_specs']]
    for b in reads:
        c.require(b['bytes']<64<<20 and bind(b['path'])==b,'Actual small GPU startup/postcheck binding passes production rules')
    denied=[]
    for path in split['GPU_denied_paths_preserved']:
        error=None
        try:
            with (ROOT/path).open('rb'):pass
        except RuntimeError as exc:error=str(exc)
        c.require(error is not None,'Every exact declared CPU-only path denied before bytes');denied.append(dict(path=path,error=error))
    # Large binary inputs are tested for real open permission with zero payload;
    # the actual owned constructor/materializer still must validate every SHA.
    protocol=read(plan['original_runtime_protocol_binding']['path']);catalog=read(plan['direction_catalog_binding']['path'])
    rows=[r for r in protocol['materials'] if r['role'] in ('checkpoint','raw_B1')]+[catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]+plan['source_gradient_rows']
    for row in rows:
        c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Actual large input identity')
        with (ROOT/row['binding']['path']).open('rb') as f:c.require(c.identity(os.fstat(f.fileno()))==row['identity'],'Actual production allowed binary handle; zero content')
    c.framework_free();save('actual_GPU_startup_postcheck_and_denied_set_v1.json',dict(status='PASS_PRODUCTION_READ_LISTS_AND_EXACT_DECLARED_DENIAL_SET',
        startup_and_postcheck_binding_count=len(reads),denied_opens=denied,exact_declared_denied_count=len(plan['GPU_forbidden_scoring_and_old_outputs']),
        all_declared_CPU_only_paths_denied=sorted(r['path'] for r in denied)==sorted(plan['GPU_forbidden_scoring_and_old_outputs']),
        large_input_open_permissions_checked=len(rows),large_parameter_or_checkpoint_content_read=False,
        whole_large_SHA_checks_deferred_to_actual_owned_readers=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))
