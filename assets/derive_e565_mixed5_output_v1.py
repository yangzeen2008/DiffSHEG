"""Derive owned mixed5 CPU checks from admitted E555; no work on import."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GEOMETRY='assets/mixed_output_geometry_e565_v1.py'
WORKER='assets/mixed_output_worker_e565_v1.py'
EXECUTOR='assets/execute_e565_two_case_mixed5_cotangent_v1.py'
PREPARER='assets/prepare_e565_two_case_mixed5_cotangent_v1.py'


def geometry():
    s=(ROOT/'assets/cross_case_output_geometry_e555_v1.py').read_text('utf8').replace("term['native_cap']","term['reference_cap']").replace("t['native_cap']","t['reference_cap']")
    s=s.replace("lineage=term['physical_primitive_lineage']","lineage=term.get('physical_primitive_lineage',term.get('active_raw_coordinate_lineage'))")
    first="        elif kind=='MSE':"
    torch_face="""        elif kind=='native_face_extreme':
            row=native[term['key']];ids=row['group_indices'];part=F[:,ids];maximum=part.max()
            with torch.no_grad():
                active=(part==maximum).nonzero().tolist();cells=[dict(frame=i,channel_index=ids[j]) for i,j in active]
                if cells!=term['active_branch']['active_cells'] or float(maximum-row['target_extreme'])<=0:raise ValueError('Actual unique max/abs branch changed')
            value=(maximum-row['target_extreme']).abs()
        elif kind=='raw_face':
            value=F[lineage['frame'],lineage['channel_index']]
"""
    analytic_face="""        elif kind=='native_face_extreme':
            row=native[term['key']];ids=row['group_indices'];part=F[:,ids];maximum=float(part.max());active=np.argwhere(part==maximum)
            cells=[dict(frame=int(i),channel_index=int(ids[j])) for i,j in active]
            need(cells==term['active_branch']['active_cells'] and maximum>row['target_extreme'],'Actual unique max/abs branch retained')
            cell=cells[0];facial[cell['frame'],cell['channel_index']]=1.;value=maximum-row['target_extreme']
        elif kind=='raw_face':
            frame,channel=lineage['frame'],lineage['channel_index'];value=float(F[frame,channel]);facial[frame,channel]=1.
"""
    assert s.count(first)==2;s=s.replace(first,torch_face+first,1);position=s.index('def analytic_adjoint');s=s[:position]+s[position:].replace(first,analytic_face+first,1)
    marker="            elif row['component']=='face_acceleration':"
    torch_jerk="""            elif row['component']=='gesture_jerk':
                dt=1/15;velocity=_rotation_log(R[:-1].transpose(-1,-2)@R[1:])/dt
                with torch.no_grad():target=_rotation_log(Rt[:-1].transpose(-1,-2)@Rt[1:])/dt
                acceleration=torch.diff(velocity,dim=0)/dt;jerk=torch.diff(acceleration,dim=0)/dt
                target_acceleration=torch.diff(target,dim=0)/dt;target_jerk=torch.diff(target_acceleration,dim=0)/dt
                endpoints=[frame-3 for frame in frames];error=jerk[endpoints][:,ids]-target_jerk[endpoints][:,ids]
                value=error.square().sum(-1).mean()
"""
    analytic_jerk="""            elif row['component']=='gesture_jerk':
                dt=1/15;joints=np.asarray(ids);S=np.swapaxes(R[:-1][:,ids],-1,-2)@R[1:][:,ids]
                target_S=np.swapaxes(Rt[:-1][:,ids],-1,-2)@Rt[1:][:,ids];w=log(S);target_w=log(target_S)
                velocity=w/dt;target_velocity=target_w/dt;acceleration=np.diff(velocity,axis=0)/dt
                jerk=np.diff(acceleration,axis=0)/dt;target_jerk=np.diff(np.diff(target_velocity,axis=0)/dt,axis=0)/dt
                endpoints=np.asarray(frames)-3;error=jerk[endpoints]-target_jerk[endpoints];value=float(np.square(error).sum(-1).mean())
                jerk_adjoint=np.zeros_like(jerk);jerk_adjoint[endpoints]=2*error/den
                acceleration_adjoint=np.zeros_like(acceleration);acceleration_adjoint[1:]+=jerk_adjoint/dt;acceleration_adjoint[:-1]-=jerk_adjoint/dt
                velocity_adjoint=np.zeros_like(velocity);velocity_adjoint[1:]+=acceleration_adjoint/dt;velocity_adjoint[:-1]-=acceleration_adjoint/dt
                eta=transpose_log(w,velocity_adjoint/dt);right=np.arange(1,60);left=right-1
                np.add.at(body,(right[:,None],joints[None,:]),eta)
                np.add.at(body,(left[:,None],joints[None,:]),-(S@eta[...,None])[...,0])
"""
    assert s.count(marker)==2;s=s.replace(marker,torch_jerk+marker,1);position=s.index('def analytic_adjoint');s=s[:position]+s[position:].replace(marker,analytic_jerk+marker,1)
    return s


def worker():
    s=(ROOT/'assets/cross_case_output_worker_e555_v1.py').read_text('utf8')
    for a,b in (
        ('readback=False):','readback=False, preflight_only=False):'),('cross_case_output_geometry_e555','mixed_output_geometry_e565'),
        ("rules = design['numeric_rules']","rules = plan['numeric_rules']"),("case['array_bindings']","case['future_array_bindings']"),
        ('responses[2]','responses[3]'),('actual_native_value','actual_value'),('native_cap','reference_cap'),
        ('Float64_case_native_violation_exact','Float64_case_violation_exact'),('Float64_weight_native_plus_moments_exact','Float64_case_four_JVP_moments_exact'),
        ('native_JVP_pairs','primitive_JVP_pairs'),('native_violation_scalar','mixed_violation_scalar'),
        ('independent_native_cotangents','independent_primitive_cotangents'),('native_values','primitive_values'),
        ('two_case_native4','two_case_mixed5'),('native4','mixed5'),('NATIVE4','MIXED5'),('E555','E565'),
        ('< 90 and peak','< (20 if readback else 120) and peak'),('CPU90s/2GiB','CPU120s/20s-readback/2GiB'),
        ('original_primal_arrays_byte_exact=78','original_primal_arrays_byte_exact=104'),('complete_tangent_arrays_validated=54','complete_tangent_arrays_validated=72'),
        ('range(3)','range(4)'),('pre_AD_four_values_and_twelve_pairings','pre_AD_five_values_and_twenty_pairings')):s=s.replace(a,b)
    marker="                want = native[term['key']]['plus_derivative']"
    replacement="""                source=native[term['key']] if term['kind']=='native' else next(row for row in response['primitive_rows'] if row['key']==term['key'])
                want=source['plus_derivative'];need(want==term['primitive_plus_slopes'][j] and source['minus_derivative']==-want,'Frozen signed own native/physical source response')"""
    assert marker in s;s=s.replace(marker,replacement)
    start=s.index("        need(analytic['no_rotation_logs'] ==");end=s.index('        expected_scalar =',start)
    s=s[:start]+"        need(not analytic['no_rotation_logs'] and analytic['minimum_principal_log_pi_gap']>1e-8,'Both packets retain actual SO3 log branches')\n"+s[end:]
    marker='    if not readback:\n        import torch'
    novelty="""    old_arrays=arrays(plan['old_seed_array_binding']);old_scott=old_arrays['Scott_cotangent'];scott=records[0]
    need(old_scott.shape==(1,60,192) and np.array_equal(old_scott[...,141:],np.zeros_like(old_scott[...,141:])),'Actual admitted old Scott seed has zero facial block')
    face_term=next(t for t in scott['case']['primitive_terms'] if t['family']=='native_face_extreme')
    own_scale=float(scott['bank']['face_std'][43]);expected_witness=face_term['actual_signed_Float64_scalar_coefficient']*own_scale
    need(own_scale>0 and expected_witness>0 and float(scott['analytic']['composite_cotangent'][0,9,184])==expected_witness,'Actual own-scale symbolic support witness realized analytically')
    witness=dict(case_id=scott['case']['case_id'],coordinate=1912,frame=9,feature_index=184,raw_channel=43,
        own_face_std=own_scale,expected_Float64_coordinate=expected_witness,old_Scott_facial_block_zero=True,
        named_Wayne_only_seed_blocks_zero_on_Scott_by_definition=True,parameter_information_still_unknown=True)
"""
    assert marker in s;s=s.replace(marker,novelty+marker)
    marker='        budget(); leaves ='
    insertion="""        if preflight_only:
            budget();p.save(p.OUT,'numerical_preflight_result_v1.json',dict(status='PASS_MIXED5_REAL_VALUES_AND20_PAIRS_BEFORE_AD',
                support_witness=witness,case_term_counts=[len(r['case']['primitive_terms']) for r in records],
                individual_pair_count=sum(len(r['term_pairs']) for r in records),CPU_output_AD_calls=0,
                CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0));return
"""
    assert marker in s;s=s.replace(marker,insertion+marker)
    start=s.index('        need(np.array_equal(q[..., 141:]');end=s.index("        need(abs(scalar-r['expected_scalar'])",start)
    support="""        mask=np.zeros_like(q,dtype=bool)
        for term in r['case']['primitive_terms']:
            if term['family']=='native_face_extreme':
                for cell in term['active_branch']['active_cells']:mask[0,cell['frame'],141+cell['channel_index']]=True
            elif term['family']=='raw_face':
                line=term['physical_primitive_lineage'];mask[0,line['frame'],141+line['channel_index']]=True
            else:
                context=term['current_metric_context'];frames=range(*context['span']) if term['family']=='amplitude_energy' else sorted({f for stencil in context['stencils'] for f in stencil})
                coordinates=[3*j+k for j in term['group_indices'] for k in range(3)]
                mask[0,np.asarray(list(frames))[:,None],np.asarray(coordinates)[None,:]]=True
        need(np.array_equal(q[~mask],np.zeros_like(q[~mask])),'Exact observed mixed output support outside prescribed primitives is zero')
        if label=='Scott':
            observed=float(q[0,9,184]);limit=rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*abs(expected_witness)
            need(observed>0 and abs(observed-expected_witness)<=limit,'Actual new positive face coordinate outside named old output-seed span')
            witness=dict(witness,actual_coordinate=observed,coordinate_limit=limit,actual_output_support_novelty_passed=True)
"""
    s=s[:start]+support+s[end:]
    s=s.replace('cases=details, combined_JVP_pairs=combined, source_array_binding=', 'cases=details, combined_JVP_pairs=combined, actual_output_support_witness=witness, source_array_binding=')
    s=s.replace('cases=details, combined_JVP_pairs=combined, joint_mixed_violation_scalar=', 'cases=details, combined_JVP_pairs=combined, actual_output_support_witness=witness, joint_mixed_violation_scalar=')
    s=s.replace('All12 analytic native/JVP pairings','All20 analytic mixed primitive/JVP pairings').replace('All6 actual and independent own-case composite/JVP products','All8 actual and independent own-case composite/JVP products').replace('All3 shared combined products','All4 shared combined products')
    return s


def executor():
    s=(ROOT/'assets/execute_e555_two_case_native4_cotangent_v1.py').read_text('utf8')
    for a,b in (
        ('e555_two_case_native4_output_cotangent','e565_two_case_mixed5_output_cotangent'),('e555_native4_CPU_preflight','e565_mixed5_CPU_preflight'),
        ('execute_e555_two_case_native4_cotangent','execute_e565_two_case_mixed5_cotangent'),('cross_case_output_worker_e555','mixed_output_worker_e565'),
        ('E555','E565'),('native4','mixed5'),('NATIVE4','MIXED5'),('120*10**9','180*10**9'),('Original120-second','Original180-second'),
        ('119*10**9','179*10**9'),('(5 if guard else 100)',"(5 if guard else 20 if prefix=='READBACK' else 150)"),
        ('def worker(readback=False):','def worker(readback=False,numeric=False):'),('readback=readback)\n\n\ndef run()', 'readback=readback,preflight_only=numeric)\n\n\ndef run()')):s=s.replace(a,b)
    marker="    elif sys.argv[1:]==['--archive-worker']:archive_worker()"
    assert marker in s;s=s.replace(marker,marker+"\n    elif sys.argv[1:]==['--numeric-worker']:\n        NS=PREP;OUT=ROOT/NS;worker(numeric=True)")
    marker="    for phase,args in (('AD',['--cpu-worker']),('READBACK',['--readback-worker'])):\n"
    assert marker in s;s=s.replace(marker,marker+"        c.require((token['owner_deadline_ns']-time.monotonic_ns())/1e9>=(150 if phase=='AD' else 30),'Reserve full remaining workers and cleanup')\n")
    return s


def preparer():
    s=(ROOT/'assets/prepare_e555_two_case_native4_cotangent_v1.py').read_text('utf8')
    for a,b in (
        ('execute_e555_two_case_native4_cotangent','execute_e565_two_case_mixed5_cotangent'),('prepare_e555_two_case_native4_cotangent','prepare_e565_two_case_mixed5_cotangent'),
        ('e554_cross_case_certificate_information_design','e564_mixed_certificate_information_design'),
        ('next_CPU_two_case_native4_execution_scope','next_CPU_mixed5_output_preparation_scope'),("['cotangent_design_binding']","['design_binding']"),
        ('e551_current_gradient_two_case_response','e561_shared_gradient_two_case_response'),
        ('cross_case_output_worker_e555','mixed_output_worker_e565'),('cross_case_output_geometry_e555','mixed_output_geometry_e565'),
        ('len(arrays)==10','len(arrays)==13'),("for b in arrays})==10","for b in arrays})==13"),('input_count\']==10','input_count\']==13'),
        ('E555','E565'),('native4','mixed5'),('NATIVE4','MIXED5'),('120*10**9','180*10**9'),('owner_seconds=120,worker_seconds=90','owner_seconds=180,worker_seconds=120')):s=s.replace(a,b)
    start=s.index('    p.c.require(geometry.count(');end=s.index('    inputs=list(',start)
    s=s[:start]+"    p.c.require(geometry.count(\"elif row['component']=='gesture_jerk':\")==2 and geometry.count(\"elif kind=='native_face_extreme':\")==2 and geometry.count(\"elif kind=='raw_face':\")==2,'Both real scalar and independent transpose branches present')\n"+s[end:]
    marker="    sources=[SOURCE,p.SOURCE,"
    s=s.replace(marker,"    sources=[SOURCE,p.SOURCE,'assets/derive_e565_mixed5_output_v1.py','assets/cross_case_output_worker_e555_v1.py','assets/cross_case_output_geometry_e555_v1.py',")
    # The source array indices used for AST and geometry checks must be explicit.
    s=s.replace("ROOT/sources[2]","ROOT/'assets/mixed_output_worker_e565_v1.py'").replace("ROOT/sources[3]","ROOT/'assets/mixed_output_geometry_e565_v1.py'")
    start=s.index("    preparation=p.save(");end=s.index("    p.test_guard(",start)
    s=s[:start]+"""    old_seed=p.read('logs/e555_two_case_native4_output_cotangent_20261020/admitted_two_case_native4_output_seeds_v1.json')['array_binding']
    p.c.require(old_seed in arrays,'Exactly declared old Scott witness archive')
    rules=p.read(design['numerical_contract_binding']['path'])
    numeric_rules=dict(value_abs=rules['value_abs'],value_rel=rules['value_rel'],primitive_slope_abs=rules['slope_abs'],primitive_slope_rel=rules['slope_rel'],normal_coordinate_abs=1e-10,normal_coordinate_rel=1e-8)
    cpu_plan=dict(input_bindings=inputs,array_bindings=arrays,blocked_parameter_paths=original['blocked_parameter_paths'],
        design_binding=design_binding,platform_binding=original['platform_binding'],original_runtime_protocol_binding=original['original_runtime_protocol_binding'],
        environment_binding=environment_binding,numeric_rules=numeric_rules,old_seed_array_binding=old_seed,
        maximum_CPU_output_AD_calls=1,owner_seconds=180,worker_seconds=120,host_RSS_bytes=2<<30,no_GPU_or_parameter_AD=True,independent_no_Torch_readback_required=True)
    preparation=p.save(ROOT/p.PREP,'preparation_plan_v1.json',cpu_plan)
"""+s[end:]
    marker='    exits=[]'
    insertion="""    numeric_plan=p.save(ROOT/p.PREP,'CPU_plan_v1.json',cpu_plan);start=time.monotonic_ns()
    numeric_token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+180*10**9,plan_binding=numeric_plan)
    p.save(ROOT/p.PREP,'run_consumed_v1.json',numeric_token)
    numeric=p.owned(ROOT/p.PREP,'NUMERIC',['--numeric-worker'],numeric_token,environment)
    p.c.require(not numeric['errors'] and numeric['resources_closed'],'Real numeric no-AD preflight and original resources closed')
    numerical=p.read(p.PREP+'/numerical_preflight_result_v1.json')
    p.c.require(numerical['CPU_output_AD_calls']==0 and numerical['individual_pair_count']==20 and numerical['case_term_counts']==[2,3],'All actual five values/twenty products before AD')
"""
    assert marker in s;s=s.replace(marker,insertion+marker)
    s=s.replace("('STOP','DEADLINE','ARCHIVE')","('STOP','DEADLINE','ARCHIVE','NUMERIC')")
    start=s.index("    ready=p.save(");end=s.index("    independent=p.save(",start)
    s=s[:start]+"    ready=p.save(ROOT/p.PREP,'ready_CPU_mixed5_execution_plan_v1.json',dict(cpu_plan,status='READY_ONE_TWO_LEAF_CPU_MIXED5_AD'))\n"+s[end:]
    s=s.replace('actual_owned_processes_closed=3','actual_owned_processes_closed=4')
    s=s.replace('Ten distinct original CPU inputs','Thirteen distinct original CPU inputs').replace('Actual ten-input archive policy','Actual thirteen-input archive policy')
    return s


if __name__=='__main__':
    for path,text in ((GEOMETRY,geometry()),(WORKER,worker()),(EXECUTOR,executor()),(PREPARER,preparer())):
        compile(text,path,'exec')
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
