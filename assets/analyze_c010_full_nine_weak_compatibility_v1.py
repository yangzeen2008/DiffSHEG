"""Frozen original source + exact scalar compatibility; no project imports."""
import ast
import datetime
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_full_nine_weak_compatibility_CPU_20261108_v1'
PREVIOUS=ROOT/'logs/c010_structured_kernel_gradient_CPU_20261108_v1'
DEFINITION=ROOT/'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
START=time.perf_counter()

def binding(p):
    b=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read_binding(b):
    p=Path(b['path']);raw=p.read_bytes()
    assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    return raw
def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encode(x) for x in v]
    return v
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(value),f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    OUT.mkdir(exist_ok=False)
    pf=json.loads((PREVIOUS/'final_state.json').read_text(encoding='utf-8'))
    question=PREVIOUS/'next_full_objective_compatibility_question.json'
    qb=next(b for b in pf['files'] if b['path'].replace('\\','/').endswith('/'+question.name))
    assert binding(question)==qb
    definition=json.loads(DEFINITION.read_text(encoding='utf-8'))
    spec=definition['training_definition']['backend_spec']
    cfg=json.loads(read_binding(spec['original_config']))
    protocol=json.loads(read_binding(spec['original_protocol']))
    archive=read_binding(spec['source_archive'])
    assert cfg['flow_matching'] and cfg['add_vel_loss'] and cfg['vel_loss_start']==-1
    assert cfg['rot_6d'] is False and cfg['diversity_loss_weight']==0
    assert cfg['expression_only'] is False and cfg['gesCondition_expression_only'] is False
    assert cfg['net_dim_pose']==192 and cfg['split_pos']==141 and cfg['expr_weight']==1
    selected={
        'trainers/ddpm_beat_trainer.py':{'forward','backward_G','_masked_batch_mean','_gesture_rotation_matrices','_gesture_angular_kinematics','_weighted_gesture_temporal_loss','_joint_expression_temporal_loss','_reduce_temporal_loss'},
        'models/flow_matching.py':{'training_losses'},
        'models/transformer.py':{'_forward_impl'},
        'utils/training_safety.py':{'weighted_prediction_mse'},
        'utils/temporal_training.py':{'expression_temporal_errors','temporal_joint_weights','temporal_frame_weights','weighted_vector_mse','topk_temporal_tail_loss'},
        'utils/prefix_conditioning.py':{'known_frame_mask','anchor_known_prefix','prediction_frame_mask','future_derivative_mask'},
    }
    source_evidence=[];texts={};trees={}
    # Only source members named above. No extraction or numerical imports.
    with zipfile.ZipFile(Path(spec['source_archive']['path'])) as z:
        for name,names in selected.items():
            raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==protocol['source_hashes'][name]
            text=raw.decode('utf-8');tree=ast.parse(text);texts[name]=text;trees[name]=tree
            nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
            assert {n.name for n in nodes}==names
            source_evidence.append(dict(member=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                functions=[dict(name=n.name,line=n.lineno,end_line=n.end_lineno,source=ast.get_source_segment(text,n),
                    ast_sha256=hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()) for n in nodes]))
    def method(member,name):return next(n for n in ast.walk(trees[member]) if isinstance(n,ast.FunctionDef) and n.name==name)
    trainer='trainers/ddpm_beat_trainer.py'
    backward=method(trainer,'backward_G')
    assigns={}
    for n in ast.walk(backward):
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='self':
                    assigns.setdefault(t.attr,[]).append(ast.unparse(n.value))
    expected=('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
        'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec')
    assert assigns['loss_model_pred']==['1000 * loss_model_pred']
    x0_calls=[n for n in ast.walk(backward) if isinstance(n,ast.Call) and ast.unparse(n.func)=='F.smooth_l1_loss']
    assert len(x0_calls)==1
    call=x0_calls[0]
    assert all(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div) and isinstance(n.right,ast.Constant) and n.right.value==.1 for n in call.args)
    assert {k.arg:ast.literal_eval(k.value) for k in call.keywords}=={'reduction':'none'}
    flow_fn=method('models/flow_matching.py','training_losses')
    clean=next(n for n in ast.walk(flow_fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='x0_pred' for t in n.targets))
    assert ast.unparse(clean.value)=='xt - t_expand * model_output'
    transformer_fn=method('models/transformer.py','_forward_impl')
    detached=next(n for n in ast.walk(transformer_fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expr_cond' for t in n.targets) and ast.unparse(n.value)=='(expression - t_expand * exp_noise_t).detach()')
    assert detached.lineno==799
    # Pin only traversed current adapters: these bind source and preserve both full-nine arms.
    adapter_paths=['assets/c010_antithetic_pair_cold_v1.py','assets/c010_antithetic_probe_source_v4.py',
        'assets/c010_antithetic_full_training_port_v1.py','assets/c010_antithetic_nine_term_adapter_v1.py',
        'assets/c010_antithetic_components_v1.py','utils/c010_auxiliary_bundle_real_backend_v1.py']
    adapter_bindings=[]
    for rel in adapter_paths:
        b=binding(ROOT/rel);assert b['sha256']==definition['source_bindings'][rel];adapter_bindings.append(b)
    term_map=[
        dict(term=expected[0],weight=1000,space='normalized state velocity residual',reduction='channel mean over 192 then equal-sample free-frame mean',route='gesture and expression fields; expression weight 1'),
        dict(term=expected[1],weight=cfg['vel_loss_weight'],space='SO3 Log(R_t^T R_t+1) angular-vector MSE, no fps multiplier',reduction='joint + conditional frame weights, future endpoint mask',route='gesture clean readout'),
        dict(term=expected[2],weight=cfg['temporal_tail_loss_weight'],space='top 10 percent squared angular-velocity-vector errors on arm-chain joints',reduction='top-k over valid joint/frame entries per sample; no weighted-vector frame multiplier',route='gesture clean readout'),
        dict(term=expected[3],weight=cfg['acc_loss_weight'],space='difference of SO3 relative-log angular velocities',reduction='same weighted gesture reduction, order 2 mask',route='gesture clean readout'),
        dict(term=expected[4],weight=cfg['jerk_loss_weight'],space='second difference of SO3 relative-log angular velocities',reduction='same weighted gesture reduction, order 3 mask',route='gesture clean readout'),
        dict(term=expected[5],weight=cfg['expression_vel_loss_weight'],space='order 1 coefficient difference MSE in raw units using exact face std',reduction='51 expression channel mean then free derivative-frame equal-sample mean',route='expression clean readout'),
        dict(term=expected[6],weight=cfg['expression_acc_loss_weight'],space='order 2 coefficient difference MSE in raw units using exact face std',reduction='same expression reduction, order 2 mask',route='expression clean readout'),
        dict(term=expected[7],weight=cfg['expression_jerk_loss_weight'],space='order 3 coefficient difference MSE in raw units using exact face std',reduction='same expression reduction, order 3 mask',route='expression clean readout'),
        dict(term=expected[8],weight=cfg['x0_rec_weight'],space='0.1 * SmoothL1((sem+1)*(xhat-Y)/0.1), beta 1',reduction='192 normalized channel mean then prediction free-frame equal-sample mean',route='both direct clean readouts'),
    ]
    assert len(term_map)==9 and all(t['weight']>0 for t in term_map)
    options={k:cfg[k] for k in ('fm_prefix_frames','fm_prefix_loss_free_only','fm_prefix_unconditional_prob','fm_prefix_context_noise_std',
        'temporal_arm_weight','temporal_forearm_weight','temporal_free_tail_frames','temporal_free_tail_weight',
        'temporal_boundary_prefix_frames','temporal_boundary_radius','temporal_boundary_weight','temporal_tail_fraction',
        'fm_joint_expression_temporal','fm_expression_condition','pose_fps','sem_rep','rot_6d','diversity_loss_weight','split_pos','net_dim_pose','n_poses')}
    # Analytic Gaussian Stein identity for the ACTUAL SmoothL1 shape, not MSE substitution.
    t=F(1,2);delta=F(1,10);gamma=F(1);var_e=F(2);cov_eG_XE=F(-1,4)
    p_in=math.erf(float(delta)/(float(t*gamma)*math.sqrt(2*float(var_e))))
    gradient_huber_b=float(t*t*gamma*gamma/delta*cov_eG_XE)*p_in
    gradient_fm_b=2*cov_eG_XE
    weighted_fm=F(1000,192)*gradient_fm_b
    weighted_huber=100/192*gradient_huber_b
    assert gradient_fm_b<0 and gradient_huber_b<0
    # Direct derivation via conditional mean E[X_E|e_G] and truncated-normal moment is equal.
    alpha=float(t*gamma/delta)
    truncated_moment=float(var_e)*alpha*p_in
    second=float(t*gamma)*float(cov_eG_XE/var_e)*truncated_moment
    assert math.isclose(second,gradient_huber_b,rel_tol=1e-14)
    write('source_functions.json',dict(status='SELECTED_FROZEN_FUNCTIONS_READ_AS_TEXT_ONLY',members=source_evidence,adapters=adapter_bindings))
    result=dict(status='COMPLETE_ORIGINAL_NINE_TERM_WEAK_OBJECTIVE_COMPATIBILITY_SCREEN',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        original_term_map=term_map,active_options=options,excluded_terms=dict(ortho='rot_6d false',diversity='weight zero'),
        gradient_routes=dict(clean_readout='xhat = X - t*v',temporal_prefix='known prediction replaced with detached supplied prefix before differentiation',
            internal_expression_condition='detached clean expression; no explicit gesture-loss chain through expression velocity output',
            shared_parameters='audio encoder is shared; detached internal condition does not imply all expression-affecting parameters receive zero gesture gradient',
            primary_target='trainer weighted_prediction_mse is used; FlowMatching return loss is not the final weighted primary scalar'),
        gaussian_smooth_l1=dict(reference='rho=.5,t=.5,known no-prefix free frame,one gesture/expression coordinate pair, fixed semantic factor gamma=1; no temporal covariance specified',
            eG_variance=var_e,covariance_eG_XE=cov_eG_XE,delta=delta,gamma=gamma,
            formula='d_b E[delta*SmoothL1(gamma*(-t*eG)/delta)] = (t^2 gamma^2/delta) Cov(eG,XE) erf(delta/(t*abs(gamma)*sqrt(2 Var(eG))))',
            central_probability=p_in,gradient_b_unweighted=gradient_huber_b,gradient_fm_b_unweighted=gradient_fm_b,
            weighted_primary_per_frame_normalized_by_192=weighted_fm,weighted_x0_per_frame_normalized_by_192=weighted_huber,
            sum_known_primary_x0_per_frame_normalized_by_192=float(weighted_fm)+weighted_huber,
            frame_reduction='All weighted values still multiply the positive selected-frame/equal-sample weight; these are not full-batch network gradients.',
            expression_temporal_direct_b_gradient=0,gesture_temporal_four_gradient='UNKNOWN',
            actual_semantic_dependence='UNKNOWN; reference fixed gamma cannot be substituted for actual semantic-weight dependence'),
        scheme_conclusions=[
            dict(scheme='original nine plus finite unbiased weak penalty',known='weak gradient zero at compatible T; cannot by itself cancel retained primary and x0 directional drift in reference',full_stationarity='UNKNOWN: four physical gesture terms and actual shared-network/prefix gradients not evaluated'),
            dict(scheme='replace main FM only, retain original clean and eight auxiliaries',known='actual SmoothL1 shape still has nonzero b drift at T in Gaussian reduction; not just an MSE issue',full_stationarity='UNKNOWN: no proven cancellation or universal impossibility'),
            dict(scheme='change clean readout or architecture',known='may separate conditional reconstruction from transport; changes objective/conditioning/shared gradients and is not an admitted drop-in patch',full_stationarity='NOT_ESTABLISHED')],
        official_definition='https://docs.pytorch.org/docs/2.7/generated/torch.nn.SmoothL1Loss.html',
        model_calls=0,array_reads=0,random_draws=0,VJP=0,updates=0,quality_measurements_added=0,remote_roles=0,
        input_bindings=[binding(question),binding(DEFINITION)]+[binding(Path(spec[k]['path'])) for k in ('original_config','original_protocol','source_archive')],
        source_binding=binding(Path(__file__)),scalar_elapsed_seconds=time.perf_counter()-START)
    write('result.json',result)
    print(json.dumps(dict(status=result['status'],terms=9,gradient_huber_b=gradient_huber_b,
        known_weighted_fm_plus_x0_b=result['gaussian_smooth_l1']['sum_known_primary_x0_per_frame_normalized_by_192'],
        actual_full_stationarity='UNKNOWN',elapsed=result['scalar_elapsed_seconds'])))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
