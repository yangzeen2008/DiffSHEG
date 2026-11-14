"""Owned CPU source/API and archived-normal audit. Never execute model or AD."""
from pathlib import Path
import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/audit_e379_directional_response_feasibility_v2.py'
ADAPTER = 'assets/directional_response_forward_ad_e379_v1.py'
NS = 'logs/e379_directional_response_feasibility_20261018_v2'
OUT = ROOT / NS
PRE = 'logs/e378_proposal_protection_20261018_v2/'
TORCH = '.venv/Lib/site-packages/torch/'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load(name):
    return read(NS + '/' + name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 4 << 20, 'Bounded audit metadata')
    with (OUT / name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def prepare():
    c.framework_free(); c.require(not OUT.exists(), 'Fresh once-only CPU audit')
    need = read(PRE + 'next_CPU_directional_response_feasibility_requirements_v1.json')
    c.require(need['no_new_model_calls_or_GPU_or_gradients_or_solve_authorized'], 'Source/API audit only')
    protocol = read('logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json')
    material = {r['role']: r for r in protocol['materials']}
    paths = dict(prior_CPU_technical_stop='logs/e379_directional_response_feasibility_20261018/CPU_outcome_v1.json', requirements=PRE+'next_CPU_directional_response_feasibility_requirements_v1.json',
        predecessor=PRE+'execution_summary_20261018_v1.json', cost=PRE+'response_acquisition_cost_options_v1.json',
        protection=PRE+'prospective_output_protection_contract_v1.json',
        protocol='logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json',
        config=material['config']['binding']['path'], anchor=material['anchor_raw']['binding']['path'],
        normal_metadata='logs/e348_derivative_acquisition_20261018/real_CPU_output_normals_and_recovery_review_v1.json',
        normals='logs/e348_derivative_acquisition_20261018/E346_same_anchor20_output_normals_v1.npz',
        manifest='logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json',
        fixed_problem=material['fixed_problem']['binding']['path'],
        map_plan='logs/e374_current28_candidate_20261018/materialization_plan_v1.json')
    source_paths = [SOURCE, ADAPTER, 'assets/diagnostic_transformer_full_generated_condition_e300_v1.py',
        'assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py',
        'utils/rollout_stage0.py','utils/rollout_stage0_runtime.py','utils/window_stitching.py',
        'utils/prefix_conditioning.py','models/flow_matching.py',
        TORCH+'utils/checkpoint.py',TORCH+'autograd/function.py',TORCH+'autograd/forward_ad.py',
        TORCH+'autograd/grad_mode.py',TORCH+'_functorch/eager_transforms.py',TORCH+'_tensor.py',
        TORCH+'nn/utils/stateless.py',TORCH+'nn/utils/_named_member_accessor.py',TORCH+'version.py']
    sources = [c.snapshot(x) for x in dict.fromkeys(source_paths + list(c.HELPERS))]
    original = {r['binding']['path']: r['binding'] for r in protocol['sources']}
    c.require(protocol['reference_sources']['complete_condition'] in original,
              'Complete-reference source was frozen in the original protocol')
    for r in sources:
        path = r['binding']['path']
        if path in original: c.require(r['binding'] == original[path], 'Actual frozen-reference source binding')
    for key in ('config','anchor'): c.require(c.snapshot(paths[key])['binding'] == material['config' if key=='config' else 'anchor_raw']['binding'], 'Original saved reference and config')
    for r in protocol['protected']: c.verify(r)
    OUT.mkdir()
    save('CPU_audit_plan_v1.json', dict(status='FROZEN_CPU_SOURCE_API_AND_ARCHIVED_NORMAL_AUDIT',
        sources=sources, inputs={k:c.snapshot(v) for k,v in paths.items()},protected=protocol['protected'],
        worker_seconds=60,parent_seconds=80,CPU_RSS_bytes=2<<30,output_bytes=12<<20,
        direct_human_reply='好按方案进行', automatic_retries=0, network_calls_authorized=0,
        AD_operations_authorized=0, GPU_authorized=False, model_construction_authorized=False,
        technical_repair='Preserve v1 CPU stop: audit misspelled the real config key encode_wav2vec2 as encode_wav2vec. Correct inherited JVP definition locator to _SingleLevelFunction.jvp. No actual model or derivative was invoked.',scope=need['next_scope']))
    print('PASS_E379_CPU_AUDIT_PREPARED',flush=True)


def worker():
    c.framework_free(); began=time.monotonic(); plan=load('CPU_audit_plan_v1.json'); token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E379_NONCE')==token['nonce'],'Original owned CPU child')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch
    import psutil
    from torch.utils import checkpoint
    from torch.autograd import forward_ad
    from torch.nn.utils.stateless import _reparametrize_module
    torch.set_num_threads(1); process=psutil.Process(); peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<60 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU60sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(x.split('.')[0] in ('models','trainers','datasets') for x in sys.modules),'No model/trainer/dataset import or CUDA initialization')
        c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<12<<20,'CPU audit12MiB cap')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()): c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    def text(path): return (ROOT/path).read_text('utf8')
    def locate(path, qualname):
        node=ast.parse(text(path)); parts=qualname.split('.')
        for part in parts:
            node=next(n for n in node.body if
                (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==part) or
                (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==part for t in n.targets)))
        return dict(path=path,start=node.lineno,end=node.end_lineno,binding=c.snapshot(path)['binding'])

    # Introspection only: do not make tensors, dual levels, gradients or models.
    c.require(torch.__version__=='2.1.0+cu121','Actual installed fixed Torch version')
    noop=checkpoint._NoopSaveInputs
    c.require('setup_context' in noop.__dict__ and 'jvp' not in noop.__dict__
        and noop.jvp is torch.autograd.Function.jvp,'Installed non-reentrant checkpoint input saver inherits unimplemented JVP')
    c.require(all(callable(getattr(forward_ad,k)) for k in ('make_dual','unpack_dual','dual_level'))
        and {'tie_weights','strict'} <= set(inspect.signature(_reparametrize_module).parameters),'Low-level dual API and temporary stateless swap are present; no actual transformation invoked')
    adapter_tree=ast.parse(text(ADAPTER)); c.require(all(isinstance(n,(ast.FunctionDef,ast.Expr)) for n in adapter_tree.body)
        and all(isinstance(n,ast.FunctionDef) or isinstance(n.value,ast.Constant) for n in adapter_tree.body),'Adapter has only definitions/docstring; no import-time execution')
    for row in plan['sources']:
        if row['binding']['path'].endswith('.py'): ast.parse(text(row['binding']['path']))

    config=get('config'); expected=dict(model_base='transformer_encoder',unidiffuser=True,encode_hubert=True,
        encode_wav2vec2=False,fm_expression_condition='x0',fm_prefix_condition=True,fm_sample_steps=50,
        fm_solver='rk4',fm_transition_blend=0,fm_rotation_speed_limit_deg=0,fm_rotation_smoothing_strength=0)
    c.require(all(config[k]==v for k,v in expected.items()),'Actual complete-reference active branches')
    model_path='assets/diagnostic_transformer_full_generated_condition_e300_v1.py'
    active_model=text(model_path); rollout=text('utils/rollout_stage0.py')
    c.require('class LinearTemporalSelfAttention(nn.Module)' in active_model and 'torch.einsum' in active_model
        and 'nn.MultiheadAttention(' not in active_model and 'scaled_dot_product_attention(' not in active_model,
        'Custom linear attention; no substituted fused SDPA implementation')
    c.require('mode != "normal"' in rollout and 'use_reentrant=False' in rollout and 'warmup = sample(features[0], prefix, False, 0).detach()' in rollout,'Normal mode avoids checkpoint; inactive self-history warmup is detached')
    facts=[dict(finding='checkpoint_input_saver_no_jvp',classification='SOURCE_API_BLOCKER_WHEN_STATE_OR_PREFIX_IS_DUAL',
        explanation='Non-reentrant checkpoint calls _NoopSaveInputs.apply on explicit state/prefix. With a live dual input, inherited Function.jvp raises NotImplementedError. setup_context exists; its absence is not the problem.',
        evidence=[locate(TORCH+'utils/checkpoint.py','_NoopSaveInputs'),locate(TORCH+'utils/checkpoint.py','_checkpoint_without_reentrant_generator'),locate(TORCH+'autograd/function.py','_SingleLevelFunction.jvp'),locate('utils/rollout_stage0.py','run_stage0_rollout')]),
        dict(finding='normal_no_grad_candidate',classification='API_POSSIBLE_MODEL_UNVERIFIED',
        explanation='torch.no_grad disables reverse graph recording but does not disable forward AD. Ordinary original sampler path avoids checkpoint rematerialization. No complete-model call or operator compatibility measurement occurred.',
        evidence=[locate(TORCH+'autograd/grad_mode.py','no_grad'),locate(TORCH+'autograd/forward_ad.py','make_dual'),locate('assets/diagnostic_live_rollout64_v1.py','OriginalNoise64Flow'),locate('utils/rollout_stage0.py','run_stage0_rollout')]),
        dict(finding='live_generated_history',classification='SOURCE_DEPENDENCY_PRESENT_OPERATOR_COVERAGE_UNVERIFIED',
        explanation='Cold-start four-window path preserves generated history via CopySlices and prefix normalization; source slice10:30 fills prefix0:20. No detach in that active history path. DDPM/legacy expression detaches and self-history warmup are inactive here.',
        evidence=[locate('utils/window_stitching.py','make_prefix_inpaint'),locate('utils/prefix_conditioning.py','normalize_prefix_condition'),locate(model_path,'UniDiffuser._forward_impl')]),
        dict(finding='actual_attention_and_audio',classification='ACTIVE_SOURCE_ONLY',
        explanation='Custom LayerNorm/Linear/softmax/einsum attention, Conv1d/BatchNorm eval HuBERT and GELU/SiLU paths. No torch MHA or fused SDPA call exists in this reference. All live forward-AD operator coverage remains to be measured.',
        evidence=[locate(model_path,'LinearTemporalSelfAttention'),locate(model_path,'MotionTransformer.__init__'),locate(model_path,'UniDiffuser._forward_impl')]),
        dict(finding='noise_precision_and_restoration',classification='PRESERVED_SOURCE_CONTRACT_NOT_RUNTIME_PROOF',
        explanation='Keep two original float32 noise draws per window in order, promote only original image boundary; original float32 empty prefix, seed+window reset, constant float32 time features, original B1 dtypes and source object/RNG/options restoration. Do not use requires_grad as proof of no forward tangent.',
        evidence=[locate('assets/diagnostic_original_noise64_v1.py','OriginalNoise64Boundary'),locate('assets/diagnostic_live_rollout64_v1.py','install_time_linear_bridges'),locate('utils/rollout_stage0_runtime.py','isolated_model_state'),locate(TORCH+'nn/utils/stateless.py','_reparametrize_module'),locate('utils/rollout_stage0.py','_EvaluationGuard')]),
        dict(finding='capture_unpacks_before_detach',classification='UNEXECUTED_ADAPTER_PREPARED',
        explanation='detach removes forward tangents. Adapter unpacks first, requires all computed tangents, checks all three generated-history boundaries and known output identity, keeps13 original primal arrays and nine tangent arrays. Only initial empty constant prefix may have an absent tangent.',
        evidence=[locate(TORCH+'_tensor.py','Tensor.detach'),locate(ADAPTER,'capture_dual_rollout'),locate(ADAPTER,'run_one_direction')])]

    metadata=get('normal_metadata'); manifest=get('manifest'); problem=get('fixed_problem')
    c.require(metadata['common_parameter_anchor_hash']==manifest['current_gradient_anchor_hash']==problem['current_anchor_hash']==
        'd052486459429a0334542821d57434c66de68c5800311fcddf42bb2b1b259aaa','Only original E346 current anchor')
    with np.load(ROOT/plan['inputs']['normals']['binding']['path'],allow_pickle=False) as z:
        c.require(z.files==['normals'],'Existing physical output normal archive only'); normals=z['normals']
    c.require(normals.shape==(20,1,60,192) and normals.dtype==np.float64 and np.isfinite(normals).all(),'Original20 complete output normals')
    c.require(metadata['output_binding']==plan['inputs']['normals']['binding'],'Original normal archive binding')
    for row,normal in zip(metadata['rows'],normals):
        c.require(hashlib.sha256(normal.tobytes()).hexdigest()==row['output_normal_sha256'],'All20 archived normal row bytes reproduced')
    with np.load(ROOT/plan['inputs']['anchor']['binding']['path'],allow_pickle=False) as z:
        c.require(hashlib.sha256(z['fixed_candidate_committed'].tobytes()).hexdigest()==metadata['committed_output_sha256'],'Existing normals refer to exact committed reference bytes')
    names=manifest['current28_metrics']; order=metadata['normal_order']; permutation=[order.index(k) for k in names[:20]]
    c.require(len(set(permutation))==20 and [r['metric'] for r in metadata['rows']]==order,'Original archive order explicitly permuted to current direction order')
    H=np.array(manifest['current20_Gram']); W=np.array(manifest['recovery28_from_current20'])
    factors=np.array([r['native_chain_factor'] for r in problem['rows']]); norms=np.sqrt(np.diag(H))
    c.require(H.shape==(20,20) and W.shape==(28,20) and np.array_equal(W[:20],np.eye(20))
        and factors[0]==problem['first_native_gradient_chain_factor'] and np.array_equal(factors[1:],np.ones(27)),'Same28 recovery and native chain factors')
    c.require(metadata['rows'][order.index(names[0])]['representation']=='squared_native_amplitude_energy','Amplitude raw normal is energy, not native absolute error')
    expected_response=factors[:,None]*(W@H)/norms[None,:]
    independent=np.array(problem['cap_relative_response_matrix'])*np.array([r['original_native_cap'] for r in problem['rows']])[:,None]
    c.require(np.allclose(expected_response,independent,rtol=3e-15,atol=1e-10),'All560 already-computed adjoint expectations independently agree; audit arithmetic tolerance is not a future JVP acceptance threshold')
    map_rows=get('map_plan')['big_files'][:20]
    c.require([r['binding'] for r in map_rows]==[r['binding'] for r in manifest['current20_maps']],'Exact original direction map order')
    for row in map_rows: c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Existing fully reviewed direction identities, no1.25GB-map reread')
    spec=dict(status='PASS_ARCHIVED_NORMAL_BINDINGS_AND_560_EXPECTATION_ALGEBRA_ONLY',
        anchor_hash=manifest['current_gradient_anchor_hash'],normal_archive_binding=plan['inputs']['normals']['binding'],
        permutation_archive_rows_to_current20=permutation,current20_basis_order=names[:20],metric_order=names,
        raw_normal_sha256_in_current_order=[metadata['rows'][i]['output_normal_sha256'] for i in permutation],
        unit_direction_norms=norms.tolist(),native_chain_factors=factors.tolist(),recovery28_from_current20=W.tolist(),
        expected_native_adjoint_response=expected_response.tolist(),
        formula='q_native[k]=factor[k]*sum_j W[k,j]*q_raw[j]; u_i=g_raw[i]/sqrt(H[i,i]); <q_native[k],J*u_i>=factor[k]*(W*H)[k,i]/sqrt(H[i,i])',
        first_raw_normal_is_squared_amplitude_energy=True,real_JVP_compatibility_proven=False,
        all28_checks_required_for_each_direction=True,new_normals_computed_by_autograd=False,
        actual_JVP_numerical_tolerance_not_selected=True,missing_responses_never_zero_filled=True)
    spec_binding=save('archived_normals_and_adjoint_expectations_v1.json',spec)
    report=dict(status='PASS_E379_CPU_SOURCE_API_FEASIBILITY_AUDIT_ONLY',torch_version=torch.__version__,
        facts=facts,active_config=expected,adapter_binding=c.snapshot(ADAPTER)['binding'],
        adjoint_spec_binding=spec_binding,checkpoint_path_direct_reuse_blocked=True,
        checkpoint_free_forward_AD_adapter_implemented_but_not_executed=True,
        actual_operator_coverage_unverified=['dual parameter temporary swap/restore','LayerNorm/Linear/softmax/einsum/GELU/SiLU','Conv1d/BatchNorm eval','generated-prefix CopySlices/casts','TorchFunctionMode original noise factories','800-field complete RK4 trajectory and guards'],
        prospective_direction_streaming=dict(parameter_tensors=552,coordinates=156042224,one_map_bytes=1248337792,
            all20_input_bytes=24966755840,all20_output_matrix_bytes=1843200,
            requirement='Stream and full-SHA check one original map in immutable named layout, normalize by fixed sqrt(Hii), no20-map stack. Original E346/B1 temporary state plus dual direction and runtime activations consume additional unmeasured memory.'),
        measured_model_JVP_seconds=None,measured_model_JVP_peak_memory=None,all20_route_selected=False,
        no_quality_change_or_training_admission=True,new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_VJPs=0,new_solves=0,new_parameter_points=0,new_updates=0)
    report_binding=save('source_API_and_unexecuted_adapter_review_v1.json',report)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget()
    review=dict(status=report['status'],report_bindings=[report_binding,spec_binding],CPU_seconds=time.monotonic()-began,
        CPU_peak_RSS_bytes=peak,all_archived_normal_rows_rehashed=20,already_computed_expected_entries=560,
        adapter_AST_only_no_invocation=True,CAPTURE_DOES_NOT_PROVE_OPERATOR_SUPPORT=True,
        new_GPU_calls=0,new_model_calls=0,new_AD_operations=0,new_solves=0,new_updates=0)
    print(json.dumps(dict(status=review['status'],binding=save('CPU_audit_review_v1.json',review))),flush=True)


def run():
    c.framework_free();plan=load('CPU_audit_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU source/API audit')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'CPU parent80sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Owned CPU child count/RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E379_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_audit_review_v1.json')['status']=='PASS_E379_CPU_SOURCE_API_FEASIBILITY_AUDIT_ONLY','Actual CPU source/API audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU Job and process handle must close'))
    result=dict(status='PASS_E379_CPU_AUDIT_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E379_CPU_AUDIT_STOP_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=result['status'],binding=save('CPU_outcome_v1.json',result),errors=errors)),flush=True)
    return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
