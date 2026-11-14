"""Source/JSON-only stopping decision and one saved-output mechanism audit design."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import ast, json, os, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e576_representation_audit_decision_20261020'
PREV='logs/e575_wayne_necessary_obstruction_20261020'
SOURCE='assets/decide_e576_representation_audit_v1.py'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
SOURCES=['utils/rollout_objectives.py','utils/rollout_stage0.py','models/flow_matching.py','models/transformer.py',
    'datasets/beat_bvh_layout.py','utils/deployment_contract.py','assets/cross_clip_contract_e523_v1.py',
    'assets/audit_e526_saved_first_triplet_v1.py','assets/two_case_finite_gate_e528_v1.py']


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return e.binding(NS+'/'+name)


def assignment(path,name):
    tree=ast.parse((ROOT/path).read_text('utf8'))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'CPU decision has no children/network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'Source/JSON-only decision, no arrays/maps/model')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_research_route_stop_or_representation_decision_scope_v1.json';scope=e.read(scope_path)
    e.require(scope['maximum_method_options']==1 and all(scope[k]==0 for k in ZERO),'One source-grounded mechanism decision only')
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']+[e.binding(x) for x in SOURCES]
    reviewed=e.read(PREV+'/independent_Wayne_original_and_output_geometry_proof_readback_v1.json')
    e.check(reviewed['proof_binding']);proof=e.read(reviewed['proof_binding']['path']);inputs.append(reviewed['proof_binding'])
    e.require(reviewed['independent_output_geometry_obstruction_passed'] and all(r['case_index']==1 for r in proof['support_rows'])
        and proof['column_residuals_exact']==['0']*5 and F(proof['weighted_constant_exact'])<0,'Admitted own-case obstruction, not assumed cross-case cause')
    # Read all five saved JSON responses to check the current amplitude branch independently of direction.
    registry_path='logs/e569_retained_Scott_two_case_response_20261020/saved_five_column_two_case_response_registry_v1.json'
    registry=e.read(registry_path);own=registry['cases'][1];baseline=None;amplitudes=[]
    for column in own['columns']:
        response=e.read(column['response_binding']['path']);inputs.append(column['response_binding'])
        rows=[r for r in response['native_rows'] if r['metric'].startswith('amplitude_absolute_error/')]
        primal=[dict(metric=r['metric'],value=r['value'],cap=r['cap'],passed=r['passed'],
                     branch={k:v for k,v in r['branch'].items() if k!='energy_slope'}) for r in rows]
        if baseline is None:baseline=primal
        e.require(primal==baseline and len(primal)==56 and response['case_id']==own['case_id'],'All56 own amplitude decisions identical across5 measured columns')
    for r in baseline:
        b=r['branch'];e.require(b['type']=='positive_amplitude_native_abs' and b['amplitude']>0 and b['abs_sign'] in (-1,1) and not b['at_abs_kink'],'Existing non-kink amplitude metadata')
        # Abs-sign is recorded by the original scoring branch. Do not manufacture a new GT tensor from rounded errors.
        amplitudes.append(dict(metric=r['metric'],actual_physical_amplitude=b['amplitude'],absolute_error=r['value'],
            original_cap=r['cap'],passed=r['passed'],relation_to_target='UNDER' if b['abs_sign']<0 else 'OVER'))
    counts=Counter(('PASS' if r['passed'] else 'FAIL')+'/'+r['relation_to_target'] for r in amplitudes)
    e.require(counts=={'FAIL/UNDER':31,'FAIL/OVER':9,'PASS/UNDER':4,'PASS/OVER':12},'Actual mixed regional amplitude deficits and excesses')
    metric='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_fingers'
    fingers=next(r for r in amplitudes if r['metric']==metric)
    e.require(not fingers['passed'] and fingers['relation_to_target']=='UNDER','Failed whole left fingers is underactive, not overshoot')
    objectives=(ROOT/'utils/rollout_objectives.py').read_text('utf8');fm=(ROOT/'models/flow_matching.py').read_text('utf8')
    e.require('errors.extend((a-b).square().sum(-1) for a, b in zip(ag, tg))' in objectives
        and 'errors.extend((a-b).square() for a, b in zip(af, tf))' in objectives
        and 'not world-space angular acceleration' in objectives,'Actual native derivative metrics are target error in the original local convention')
    e.require('target_v = x1 - x0' in fm and 'xt = (1.0 - t_expand) * x0 + t_expand * x1' in fm,'Original FM state path, not a learned envelope/shape factorization')
    anchors=[]
    for path,names in {'utils/rollout_objectives.py':['_physical','_groups','_temporal','_amplitude','compute_rollout_objectives'],
        'utils/rollout_stage0.py':['run_stage0_rollout'],'models/flow_matching.py':['FlowMatching'],
        'models/transformer.py':['UniDiffuser'],'assets/cross_clip_contract_e523_v1.py':['adapt','profile_output']}.items():
        nodes={n.name:n for n in ast.parse((ROOT/path).read_text('utf8')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        for name in names:
            n=nodes[name];anchors.append(dict(binding=e.binding(path),symbol=name,line=n.lineno,end_line=n.end_lineno))
    names=assignment('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS')
    faces=assignment('utils/deployment_contract.py','FACIAL_CHANNELS')
    groups={'all':list(range(47))}
    for side,prefix in (('left','L'),('right','R')):
        groups[side+'_arm']=[names.index(prefix+k) for k in ('Shoulder','Arm','Arm1','Hand')]
        groups[side+'_fingers']=[i for i,n in enumerate(names) if n.startswith(prefix+'Hand') and n!=prefix+'Hand']
    groups.update(face=list(range(51)),mouth_jaw=[i for i,n in enumerate(faces) if n.startswith(('mouth','jaw'))])
    groups['other_face']=[i for i in range(51) if i not in groups['mouth_jaw']]
    e.require([len(groups[k]) for k in ('left_arm','right_arm','left_fingers','right_fingers','mouth_jaw','other_face')]==[4,4,18,18,27,24],'Authoritative47/51 groups, not independent envelope controls')
    old_readback_path='logs/e526_saved_first_triplet_readback_20261020/independent_saved_triplet_readback_v1.json'
    old_readback=e.read(old_readback_path);old_plan_path='logs/e525_first_cross_clip_triplet_20261020/execution_plan_v1.json';old_plan=e.read(old_plan_path)
    inputs += [e.binding(old_readback_path),e.binding(old_plan_path)]
    archive_bindings=old_readback['all_raw_bindings']+[old_plan['scoring_only_inputs_binding']]
    e.require(len(archive_bindings)==4 and all(x['path'].endswith('.npz') for x in archive_bindings)
        and old_readback['original_E525_stop_preserved'] and old_readback['passed_native173']==75,'Original admitted3-method outputs plus scoring-only GT/statistics metadata')
    # Metadata-only availability check. Current stage deliberately does not hash or read archive bytes.
    availability=[]
    for b in archive_bindings:
        path=ROOT/b['path'];e.require(path.is_file() and path.stat().st_size==b['bytes'],'Saved small archive exists with original size')
        availability.append(dict(binding=b,exists_and_size_matches=True,content_not_read_this_stage=True))
    total=sum(b['bytes'] for b in archive_bindings)
    e.require(total<2<<20,'Proposed audit inputs below2MiB, no gigabyte maps or GPU state')
    for b in inputs:e.check(b)
    (ROOT/NS).mkdir(exist_ok=False)
    facts=save('actual_amplitude_and_metric_semantics_inventory_v1.json',dict(status='SOURCE_AND_ALL56_SAVED_WAYNE_AMPLITUDE_FACTS',
        source_anchors=anchors,all56_original_amplitude_rows=amplitudes,amplitude_branch_counts=dict(counts),
        all_five_response_columns_have_identical_primal_branch_metadata=True,left_fingers_full=fingers,
        derivative_component_MSE_is_target_error_not_prediction_self_jerk=True,
        original_gesture_derivative_convention='preceding_body_log_then_untransported_component_differences',
        scalar_MSE_alone_does_not_identify_prediction_energy_target_energy_or_alignment=True,
        source_groups=groups,all_and_subgroups_overlap=True,gesture_amplitude_is_SO3_all_pair_RMS_not_derivative_RMS=True,
        face_amplitude_is_temporal_std_not_level_or_physical_bound=True,
        current_FM_state_is_normalized141_axis_angle_plus51_face=True,
        deployment_base_already_audio_speaker_history_conditional=True,arrays_read=False,**ZERO))
    decision=save('scientific_route_stop_and_minimum_information_value_decision_v1.json',dict(
        status='STOP_BASIS_CORRECTION_ROUTE_DEFER_REPRESENTATION_IMPLEMENTATION_ALLOW_ONE_CHEAP_ARCHIVED_DIAGNOSTIC_DESIGN',
        exact_obstruction_binding=reviewed['proof_binding'],facts_binding=facts,
        stopped=['Repeated optimization in the same5-column model','Conditional gate over the same5-column first-order repair','Automatic new gradient/direction acquisition'],
        remaining_hypothesis='A regional/time-dependent activity representation may help only if a physically defined derivative-magnitude versus temporal-alignment analysis identifies a resolved and relevant defect. Current mixed amplitude deficits/excesses and MSE alone do not establish it.',
        missing_information=['Separate prediction and target derivative energies and their cross moment on identical support',
            'Separate seam/interior contributions at true30/40/50 commit boundaries','Check all original physical/floor/OR duties rather than selected finger errors'],
        information_value='Three existing Wayne methods and an already admitted scoring view are about1.19MB. One CPU readback can separate error magnitude from alignment without model loading or new generation; this is cheaper than speculative architecture/GPU work.',
        decision_for_option_B='No implementation or training justified now. Design exactly one saved-output mechanism audit; absence of a resolved mechanism ends this branch rather than launching more plans.',
        causal_mechanism_identified=False,new_architecture_required_by_proof=False,novelty_or_effectiveness_claimed=False,
        exposed_development_cases_not_independent_test=True,quality_counts_unchanged=dict(Scott=173,Wayne=75,total_per_case=173),**ZERO))
    protocol=save('one_saved_output_derivative_magnitude_alignment_audit_design_v1.json',dict(
        status='DESIGNED_NOT_EXECUTED_CPU_ARCHIVE_AUDIT',hypothesis='Can the original saved scalar derivative MSE be attributed to a resolved derivative-magnitude mismatch and/or temporal alignment difference on the same physical support, rather than treating it as self-jitter?',
        archive_metadata_only=availability,total_proposed_archive_bytes=total,archive_content_verified_this_stage=False,
        original_case=old_plan['case'],methods=list(old_plan['case']['point_order']),new_samples=0,
        requirements=['Before reading any archive verify exact original hashes, schema, original E526 admission and same-case/same-seed/state provenance.',
            'Use only fixed_candidate_committed, original GT first60 and original aa/face statistics; never change or rescale generated outputs. Other serialized arrays may be read only for original prefix/schema checks.',
            'CPU-only original physical141AA+51face denormalization and SO3 log/local derivative conventions; no network, checkpoint, maps, CUDA device or AD.',
            'Compare all173 original native profile values for each saved method against its own original admitted JSON before interpreting new quantities; replay original full physical/floor/OR decisions without weakening a cap.',
            'For each velocity/acceleration/jerk component, each original region and full/seam/interior support: compute P=mean squared predicted derivative, T=mean squared target derivative, C=mean inner product, E=mean squared error. Gesture uses vector-norm reduction and face uses channel-wise reduction.',
            'Report E=P+T-2C; when P,T positive decompose E=(sqrt(P)-sqrt(T))^2+2(sqrt(P*T)-C), and cosine=C/sqrt(P*T). Preserve raw values and measured numerical residuals; no fitted scale, shifted time, clipping to pretend exactness or changed thresholds.',
            'Zero derivative energy means normalized alignment undefined; report it explicitly, do not add an arbitrary epsilon. Near-static and near-pi cases need numerical-resolution reporting, never automatic success.',
            'Derivative magnitude is not the original pairwise motion amplitude. Report all56 original amplitude branches separately and all component seam/interior supports; whole-region all aggregates overlap their subgroups.',
            'Independent direct-error and P/T/C reconstructions must agree at a documented numerical verification scale, separate from scientific tolerance0. No stability/error certificate for the network implied.',
            'Report both original B1 and CFM comparisons, exact case identity, original E525 terminal STOP and subsequent E526 readback. No selective row omission or use as untouched test.'],
        pose_error_not_in_vector_alignment_decomposition='SO3 geodesic pose error is not a subtraction of two pose vectors; retain original gate only.',
        stopping_rules=['Any original binding/schema/metric reproduction failure -> STOP_NO_MECHANISM_CONCLUSION; preserve failure, no automatic workaround or GPU.',
            'If missing quantities cannot be resolved from these existing outputs -> STOP_UNRESOLVED_NO_ARCHITECTURE.',
            'Resolved decomposition is descriptive evidence only. If it supplies no concrete representation-specific, testable benefit beyond original scalar facts -> stop this candidate investigation.',
            'Even a clear magnitude/alignment pattern gives no training admission, no guarantee the envelope representation fixes it, no gate implementation and no automatic follow-on experiment. Make one explicit benefit/cost verdict.'],
        owner_seconds=120,worker_RSS_bytes=2<<30,maximum_attempts=1,automatic_retries=0,
        intended_CPU_math_only=True,model_or_training_implementation=False,**ZERO))
    next_scope=save('next_one_CPU_saved_output_mechanism_audit_scope_v1.json',dict(
        status='CPU_ONLY_PREPARE_AND_ONE_EXISTING_WAYNE_TRIPLET_MECHANISM_AUDIT',
        input_bindings=[facts,decision,protocol]+inputs,archive_bindings=archive_bindings,
        scope='Prepare and independently preflight one120s/2GiB CPU-only readback of the3 original Wayne B1/CFM/E521 output archives and its already admitted GT/statistics scoring archive. Exact archive hash/schema and source/provenance checks before use. Reproduce all original173 metrics and full native/physical/floor/OR gates, then derivative magnitude/alignment decomposition with true seam/interior supports and all original amplitude branches. Independent numerical readback and explicit cost/benefit/stopping decision. No model/parameter maps/checkpoint, GPU/AD/network, learned representation/gate implementation, output mutation/rescaling/time shift, solver/coefficient/direction/point, new case, training, manuscript, automatic retry or automatic follow-on experiment. If preparation or one audit fails, preserve STOP and decide without acquiring GPU information.',
        maximum_attempts=1,owner_seconds=120,worker_RSS_bytes=2<<30,new_method_options=0,automatic_retries=0,**ZERO))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E576_RESEARCH_STOP_AND_ARCHIVED_MECHANISM_AUDIT_DESIGN',input_bindings=inputs,
        facts_binding=facts,decision_binding=decision,protocol_binding=protocol,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,archive_contents_read=False,
        production_source_edited=False,method_implementation_started=False,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E576_DECISION',Wayne_failed_underactive_amplitude_rows=31,
        Wayne_failed_overactive_amplitude_rows=9,proposed_archive_bytes=total,new_GPU_calls=0,new_solver_calls=0)))


if __name__=='__main__':main()
