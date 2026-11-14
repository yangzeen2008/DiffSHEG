"""Compare two mechanisms, and design one cheap falsifier before implementation."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e574_conditional_method_decision_20261020'
PREV='logs/e573_minimum_finite_quality_test_design_20261020'
SOURCE='assets/design_e574_method_change_decision_v1.py'
PROOF='logs/e571_five_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'
SOURCES=['models/flow_matching.py','models/transformer.py','utils/rollout_stage0.py','utils/rollout_objectives.py','assets/fixed_triplet_state_e524_v1.py',
    'assets/two_case_finite_gate_e528_v1.py','paper-workbench/records/2026-10-18-evidence-driven-innovation-candidates.md']
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No design children/network/solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'JSON/source method design only')
    sys.addaudithook(audit)
    path=PREV+'/next_CPU_method_change_decision_scope_v1.json';scope=e.read(path)
    inputs=[e.binding(path),e.binding(SOURCE),e.binding(PROOF),e.binding(PREV+'/post_delivery_check_v1.json')]+scope['input_bindings']+[e.binding(x) for x in SOURCES]
    proof=e.read(PROOF);bank=e.read(proof['contract_binding']['path']);inputs.append(proof['contract_binding'])
    finite=e.read(PREV+'/existing_finite_two_case_quality_replay_v1.json');e.require(finite['joint_verdict']=='FAIL' and [r['verdict'] for r in finite['cases']]==['PASS','FAIL'],'Actual finite failure, not local proof alone')
    e.require(scope['maximum_method_options']==2 and proof['column_residuals_exact']==['0']*5 and len(bank['columns'])==5,'Frozen five-column evidence and at most2 method alternatives')
    anchor_checks=[]
    anchors={'models/flow_matching.py':['FlowMatching'],'models/transformer.py':['UniDiffuser'],'utils/rollout_stage0.py':['_copy_features','run_stage0_rollout'],
        'utils/rollout_objectives.py':['_physical','_amplitude','compute_rollout_objectives'],'assets/fixed_triplet_state_e524_v1.py':['construct'],'assets/two_case_finite_gate_e528_v1.py':['evaluate_case','evaluate_joint']}
    for source,names in anchors.items():
        text=(ROOT/source).read_text('utf8');nodes={n.name:n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for name in names:
            e.require(name in nodes,'Actual source interface '+name);n=nodes[name];anchor_checks.append(dict(source_binding=e.binding(source),symbol=name,line=n.lineno,end_line=n.end_lineno))
    stage=(ROOT/'utils/rollout_stage0.py').read_text('utf8');model=(ROOT/'models/transformer.py').read_text('utf8');construction=(ROOT/'assets/fixed_triplet_state_e524_v1.py').read_text('utf8')
    e.require('Targets belong to the external loss and are never accepted by this API.' in stage and '_FEATURE_KEYS' in stage
        and 'audio_emb' in model and 'person_id' in model and "if point=='fixed_E521':" in construction,'Existing conditional model and protected fixed-point route')
    weights=list(map(F,proof['proof_weights_exact']));blocks=[]
    for ci in (0,1):
        residual=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,proof['support_rows']) if r['case_index']==ci),F(0)) for j in range(5)]
        blocks.append(residual)
    e.require(all(blocks[0][j]+blocks[1][j]==0 for j in range(5)) and any(blocks[0]) and any(blocks[1]),'Current certificate uses cancellation across the two cases')
    case_rows=[[r for r in bank['conjunction_rows'] if r['case_index']==i] for i in (0,1)];case_or=[[r for r in bank['OR_groups'] if r['case_index']==i] for i in (0,1)]
    e.require([len(r) for r in case_rows]==[13585,13583] and all(F(r['constant_exact'])>=0 for r in case_rows[0]),'Scott unchanged point already satisfies own constraints; whole Wayne case retained')
    for b in inputs:e.check(b)
    (ROOT/NS).mkdir(exist_ok=False)
    cross=save('cross_case_certificate_coupling_and_necessary_relaxation_v1.json',dict(status='CURRENT_CERTIFICATE_REQUIRES_SHARED_CASE_COORDINATES',original_proof_binding=e.binding(PROOF),
        full_contract_binding=proof['contract_binding'],per_case_exact_weighted_column_residuals=[list(map(str,x)) for x in blocks],shared_exact_residuals=['0']*5,
        conceptual_relaxation='Replace one shared5-coordinate vector by two abstract case-local5-coordinate vectors. This is a necessary relaxation for any deployable conditioning gate, not a case-ID/GT oracle proposed for deployment.',
        current_proof_not_a_certificate_for_relaxed10_column_block_matrix=True,relaxed_block_residuals_exact=[str(x) for row in blocks for x in row],
        no_claim_that_relaxation_is_feasible=True,no_claim_that_deployable_gate_can_realize_arbitrary_case_vectors=True,
        case_AND_row_counts=[len(r) for r in case_rows],case_OR_counts=[len(g) for g in case_or],case_OR_alternative_counts=[sum(len(x['alternatives']) for x in g) for g in case_or],
        Scott_existing_zero_displacement_satisfies_own_saved_AND=True,Wayne_own_five_column_necessary_feasibility='UNKNOWN',
        local_relaxation_result_cannot_prove_finite_quality=True,**ZERO))
    options=save('two_source_grounded_method_options_v1.json',dict(status='TWO_MECHANISMS_COMPARED_NO_IMPLEMENTATION',source_anchors=anchor_checks,
        existing_model_already_conditioned_on_audio_speaker_and_history=True,fixed_global_parameter_correction_does_not_make_outputs_input_independent=True,
        options=[dict(id='A',name='Deployable-condition gate over the existing frozen correction basis',
            conceptual_definition='theta(z)=theta_E521 + D beta_phi(z), D the5 already measured directions; beta_phi is one shared learned policy of permitted audio/style features, evaluated once from the first already-visible window and held fixed through the whole rollout. No policy weights, coefficients or parameter point defined now.',
            changed_dependency='The correction coefficients themselves may vary with deployable conditions; the current correction has one globally fixed coefficient vector. The base generator is already conditional.',
            evidence='The current six-row proof annihilates a shared vector only through nonzero, opposite per-case weighted responses. That proof alone cannot exclude case-conditional coefficients.',
            limitation='A shared deployable gate is less flexible than arbitrary per-case coordinates. Wayne may be infeasible even alone in this5-direction local basis; finite effects and learned out-of-case behavior remain untested.',
            minimum_falsifier='One CPU proof-only search on all13583 Wayne necessary AND rows, with own7OR/13680 alternatives retained. A negative exact certificate rejects this basis-only first-order gate route before implementation.',
            immediate_new_GPU_required=0,full_implementation_or_training_cost='UNKNOWN_NOT_ADMITTED',
            decision='PREFERRED_CONDITIONAL_SPEC_ONLY_AFTER_CHEAP_NECESSARY_CHECK',not_yet_recommended_for_GPU_or_training=True),
            dict(id='B',name='Deployment-conditioned regional activity/envelope and motion-shape representation',
            conceptual_definition='Predict region/time-dependent activity from permitted audio/style context jointly with physical gesture/face shape; investigate a training representation rather than post-hoc raw-axis-angle or GT-based rescaling.',
            changed_dependency='Introduces new regional temporal representation freedom beyond a fixed global5-column parameter correction basis.',
            evidence='Finite failures and repeated supports involve regional amplitude and left-finger jerk together; lower jerk alone is not adequate under the original amplitude/floor protections.',
            limitation='No causal proof that factorization fixes the failures; overlapping joint groups, SO3 log branches, prefix consistency, near-static behavior and face bounds need a separate validated design.',
            minimum_falsifier='A later mechanism-specific data/representation audit and matched-activity finite comparison would be required. Not prepared or executed now.',
            immediate_new_GPU_required=0,full_implementation_or_training_cost='UNKNOWN_AND_BROADER_THAN_OPTION_A',
            decision='DEFER_NO_AUTOMATIC_IMPLEMENTATION_OR_TRAINING',novelty_or_effectiveness_not_claimed=True)],
        recommendation='First test the necessary Wayne-only relaxation for optionA with one cheap CPU proof search. Do not implement a gate if this relaxation is already locally obstructed; absence of a certificate is UNDECIDED, not permission for training. OptionB remains deferred.',
        research_record_is_historical_candidate_context_not_current_quality_or_novelty_proof=True,**ZERO))
    spec=save('conditional_gate_bounded_implementation_spec_not_ready_v1.json',dict(status='CONDITIONAL_SPEC_NOT_IMPLEMENTATION_OR_EXECUTION_READY',option_id='A',
        hard_dependency=cross,necessary_Wayne_check_result='NOT_RUN',implementation_started=False,policy_parameters_created=False,
        deployment_inputs=['first already-visible window audio/mel/HuBERT-derived permitted audio features','existing speaker/style feature if part of original deployment API'],
        forbidden_inputs=['target motion or facial GT','native/physical scores','reference-output errors','case_id/clip lookup table','future generated motion','sealed holdout outputs','test-time per-case optimization'],
        computational_placement='A separate diagnostic adapter before parameter-state construction; choose one abstract policy output for the entire rollout, not changing coefficients inside RK4 stages or across generated prefixes.',
        neutral_behavior='A zero policy output must reproduce exact original E521 state/output as an identity control. This is a future invariant, not a trained candidate or a new numerical vector selected now.',
        protected_source_interfaces=anchor_checks,
        do_not_weaken_existing_E521_state_hash_guards=True,new_method_requires_distinct_state_hash_and_provenance=True,
        finite_gate_integration='Reuse original case-local scientific gates. Existing evaluate_joint pins E521 and must not be bypassed to label a new state E521; any future method needs a distinct provenance wrapper retaining exact own-case caps and all native/physical/floor/local/OR acceptance.',
        learned_policy_requirement='Use a declared training/development protocol and shared deployable policy. Do not fit a Scott/Wayne ID switch or use their GT as deployment input; these two exposed cases are only a development mechanism screen.',
        costs='Single CPU necessary-relaxation proof first; policy training, full parameter-state materialization and finite GPU costs remain unknown. No training/GPU schedule issued.',
        stop_rules=['Wayne-only exact local obstruction => do not build/train this basis-only first-order repair route.',
            'UNDECIDED => no feasibility, quality or deployment claim; reassess a specific cheap next check before implementation.',
            'Any later finite candidate must pass both full original cases; derivative/rank or average loss never substitutes.'],
        no_default_behavior_change=True,no_training_admission=True,**ZERO))
    protocol=save('one_CPU_Wayne_only_five_column_obstruction_design_v1.json',dict(status='DESIGNED_NOT_EXECUTED_NECESSARY_MECHANISM_SCREEN',full_joint_contract_binding=proof['contract_binding'],
        review_binding=cross,source_case_index=1,expected_case_id=finite['cases'][1]['case_id'],unchanged_column_roles=bank['columns'],
        required_original_AND_rows=13583,required_original_OR_groups=7,required_original_OR_alternatives=13680,
        selection='Select every conjunction row and everyOR group whose original case_index is1, in unchanged original order. Do not discard any failed/passed/physical/floor rows, renumber original lineage or relax own caps.',
        question='Is the necessary Wayne-only5-coordinate relaxation already exactly obstructed? This is not a retry of the original shared two-case problem.',
        maximum_solver_calls=1,solver_seconds=20,owner_seconds=120,worker_RSS_bytes=2<<30,
        variables='Nonnegative proof multipliers only; no correction or policy coefficients.',equalities='Five original saved derivative columns weighted exactly zero; weights normalized to one.',
        exact_admission='At most6 original Wayne support rows, exact original unscaled nonnegative weights summing1, five strictly zero residuals and strictly negative original weighted constant. Independently verify support and Cramer/original output geometry.',
        outcomes=dict(exact_obstruction='Reject this basis-only first-order conditioned-gate route at this point; not global/nonlinear or all conditional methods impossible.',
            no_exact_certificate='UNDECIDED; no feasible gate or finite-quality claim, no automatic retry/training/GPU.'),
        all_original_OR_retained=True,automatic_retries=0,new_solver_calls=0,**{k:v for k,v in ZERO.items() if k!='new_solver_calls'}))
    next_scope=save('next_CPU_Wayne_only_mechanism_screen_scope_v1.json',dict(status='CPU_ONLY_PREPARE_AND_IF_PREFLIGHT_PASSES_ONE_WAYNE_NECESSARY_SCREEN',
        input_bindings=[protocol,cross,options,spec]+inputs,
        scope='CPU-only prepare and independently validate the original Wayne-only full5-column necessary relaxation as a falsifier for the condition-gated existing-basis method. Preserve all13583 original AND rows and7OR/13680 alternatives, exact identities/caps and current branches. Test actual saved4/5-column certificates and nonnegative Scott baseline bookkeeping without fitting correction coordinates. Bind isolated owned120s STOP/deadline/2GiB worker and exact up-to6-row validator; if preflight passes execute at most one20s proof-only search and independent readback. No GPU/AD/model/policy implementation/parameter or output seed/coefficients/point/step/training/new case, retry/fallback, or automatic optionB implementation. Results only exact saved Wayne obstruction or UNDECIDED; no conditional-method success claim.',
        maximum_solver_calls=1,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E574_TWO_METHOD_MECHANISM_DECISION_AND_MINIMUM_FALSIFIER',input_bindings=inputs,coupling_binding=cross,options_binding=options,spec_binding=spec,protocol_binding=protocol,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,arrays_or_maps_read=False,production_source_edited=False,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E574_METHOD_DECISION',method_options=2,preferred='CONDITION_GATED_BASIS_ONLY_IF_NECESSARY_SCREEN_SURVIVES',next_GPU_calls=0,next_maximum_CPU_solver_calls=1)))


if __name__=='__main__':main()
