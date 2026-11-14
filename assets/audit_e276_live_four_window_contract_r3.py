# -*- coding: utf-8 -*-
"""CPU-only original live four-window input and precision contract audit.

Executes original sampler's exact AST prefix BEFORE any velocity function,
actual prefix helpers, and actual full-unit objectives. No network callback,
checkpoint deserialization, CUDA call, optimizer, or new trajectory generation.
"""
from pathlib import Path
import ast, hashlib, importlib, importlib.abc, importlib.util, json, sys, time, types

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
NS = 'logs/e276_live_four_window_contract_20261014_r3'
OUT = ROOT / NS
PLAN = 'logs/e275_real_rk4_float64_combination_20261014/next_live_four_window_contract_design_v1.json'
SOURCE = 'assets/audit_e276_live_four_window_contract_r3.py'
ADAPTER = 'assets/diagnostic_original_noise64_v1.py'
require = common.require


def binding(path):
    return common.snapshot(path)['binding']


def save(name, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+'\n').encode('utf8')
    require(len(raw) < 2 << 20, 'CPU metadata cap')
    with (OUT/name).open('xb') as handle:
        handle.write(raw)
    return binding(NS+'/'+name)


def prepare():
    common.framework_free()
    require(not OUT.exists(), 'Fresh audit namespace')
    plan = json.loads((ROOT/PLAN).read_bytes())
    rows = [plan['parent_binding'], plan['original_case_protocol_binding']]+plan['material_bindings']+plan['source_bindings']
    for row in rows:
        require(binding(row['path']) == row, 'Original full material/source binding')
    base = str(Path(plan['original_case_protocol_binding']['path']).parent).replace('\\','/')
    rows += [binding(base+'/source_protocol.json'), binding(base+'/local_config.json')]
    provenance = json.loads((ROOT/base/'source_protocol.json').read_bytes())
    for path, digest in provenance['provenance_sha256'].items():
        row = binding(path)
        require(row['sha256'] == digest, 'Exact original source provenance: '+path)
        rows.append(row)
    original = json.loads((ROOT/base/'protocol.json').read_bytes())
    rows += [binding(base+'/'+p) for p in original['statistics']['bundled_files']]
    generated = json.loads((ROOT/'logs/e266_saved_endpoint_vjps_20261013/protocol_v1.json').read_bytes())['materials'][1]['binding']
    require(binding(generated['path']) == generated, 'Full actual archived cold trajectory')
    rows += [generated, binding(SOURCE), binding(ADAPTER), binding('article/thesis_draft.md'), binding(PLAN)]
    files = sorted({p.relative_to(ROOT).as_posix() for folder in ('models','datasets','utils','trainers') for p in (ROOT/folder).rglob('*.py')})
    sources = [binding(p) for p in files]
    for row in sources:
        compile((ROOT/row['path']).read_bytes(), row['path'], 'exec', dont_inherit=True)
    OUT.mkdir()
    save('protocol_v1.json', dict(status='FROZEN_CPU_ONLY_FULL_UNIT_CONTRACT_AUDIT', bindings=rows, project_sources=sources,
        base=base, original_cases=plan['original_cases'], generated_binding=generated,
        max_seconds=120, model_calls=0, GPU_calls=0, optimizer_updates=0, training_authorized=False,
        sealed_outputs_read=False, numerical_scope='CPU real factories/prefix/objective contracts; no fresh generated trajectory or parameter gradient claim',
        original_gate='0/2 unchanged', quality='NOT_EVALUATED', independent_review=False))
    print('PREPARED_E276_CPU_ONLY')


def run():
    started = time.monotonic()
    p = json.loads((OUT/'protocol_v1.json').read_bytes())
    require(not (OUT/'run_consumed_v1.json').exists(), 'One audit execution')
    save('run_consumed_v1.json', dict(started=time.time(), CPU_only=True))
    def budget():
        require(time.monotonic()-started < p['max_seconds'], 'CPU audit deadline')
        require(not (OUT/'STOP.json').exists(), 'CPU audit STOP')
    for row in p['bindings']+p['project_sources']:
        require(binding(row['path']) == row, 'Frozen audit input: '+row['path'])
        budget()
    import numpy as np
    import torch
    require(str(torch.__version__) == '2.1.0+cu121' and not torch.cuda.is_initialized(), 'Installed runtime, no CUDA initialization')
    torch.set_num_threads(1)
    # Execute only actual project leaves, never side-effectful package initializers.
    leaves = {}
    for package in ('models','datasets','utils','trainers'):
        require(package not in sys.modules, 'Fresh real project package')
        module = types.ModuleType(package)
        module.__path__ = []
        module.__package__ = package
        module.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = module
    for row in p['project_sources']:
        name = row['path'][:-3].replace('/', '.')
        if name.endswith('.__init__'): name = name[:-9]
        leaves[name] = row
    executed = []
    class Loader(importlib.abc.Loader):
        def create_module(self, spec): return None
        def exec_module(self, module):
            row = leaves[module.__name__]
            require(binding(row['path']) == row, 'Real leaf identity')
            module.__file__ = str(ROOT/row['path'])
            exec(compile((ROOT/row['path']).read_bytes(), module.__file__, 'exec', dont_inherit=True), module.__dict__)
            executed.append(row['path'])
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'): return None
            require(name in leaves and target is None, 'Real bound leaf only: '+name)
            row = leaves[name]
            return importlib.util.spec_from_file_location(name, str(ROOT/row['path']), loader=Loader(),
                submodule_search_locations=[] if row['path'].endswith('/__init__.py') else None)
    sys.meta_path.insert(0, Finder())
    from utils.prefix_conditioning import normalize_prefix_condition
    from utils.window_stitching import make_prefix_inpaint
    from utils.rollout_objectives import compute_rollout_objectives, rollout_support, COMPONENTS
    from assets.diagnostic_original_noise64_v1 import OriginalNoise64Boundary
    base = ROOT/p['base']
    source = json.loads((base/'source_protocol.json').read_bytes())
    original = json.loads((base/'protocol.json').read_bytes())
    with np.load(base/'inputs.npz', allow_pickle=False) as z: bank = {k:z[k].copy() for k in z.files}
    require({k:list(v.shape) for k,v in bank.items()} == original['input_shapes'], 'All exact original bank shapes')
    require({k:str(v.dtype) for k,v in bank.items()} == original['input_dtypes'], 'All exact bank dtypes')
    require(all(np.isfinite(v).all() for v in bank.values()), 'All original fields finite')
    semantic = []
    for row in source['semantic_source']['rows']:
        value = bank['sem'][row['source_index'], row['window_index']]
        digest = hashlib.sha256(value.tobytes()).hexdigest()
        require(digest == row['sem_float32_sha256'], 'Actual original semantic row provenance')
        semantic.append(dict(source=row['source_index'],window=row['window_index'],sha256=digest))
    require(len(semantic) == 10, 'Ten original open-train semantic rows')
    for k, path in [('aa_mean','axis_angle_mean.npy'),('aa_std','axis_angle_std.npy'),('face_mean','facial52/json_mean.npy'),('face_std','facial52/json_std.npy')]:
        raw_stat = np.load(base/'statistics'/path, allow_pickle=False)
        expected = np.maximum(raw_stat, np.float32(.01)) if k == 'aa_std' else raw_stat
        require(np.array_equal(bank[k], expected), 'Exact original stats/floor: '+k)
    overlaps = []
    audio_overlap_differences = []
    with np.load(ROOT/'bvh_output/official_diffsheg/shared_speaker_replication_v1/inputs.npz',allow_pickle=False) as e149:
        for key in ('target','mel','hubert','speaker'):
            require(np.array_equal(bank[key],e149[key][:,:5]),'Byte-exact original E149 condition lineage: '+key)
    for s in range(2):
        require(np.all(bank['speaker'][s] == source['sources'][s]['speaker_zero_based']), 'Correct external/bank speaker mapping')
        for w in range(5):
            require(np.array_equal(bank['target'][s,w],bank['gt_normalized'][s,w*10:w*10+34]), 'Full 74-frame target/window lineage')
        for w in range(4):
            for key in ('target','sem'):
                require(np.array_equal(bank[key][s,w,10:],bank[key][s,w+1,:24]), 'Actual modality overlap: '+key)
                overlaps.append((s,w,key))
            for key in ('mel','hubert'):
                a,b=bank[key][s,w,10:],bank[key][s,w+1,:24]
                audio_overlap_differences.append(dict(source=s,window=w,modality=key,differing_values=int(np.count_nonzero(a!=b)),max_abs_difference=float(np.abs(a-b).max())))
    raw_std = np.load(base/'statistics/axis_angle_std.npy', allow_pickle=False)
    norm_aa = (bank['raw_gt_axis_angle']-bank['aa_mean']) / np.maximum(bank['aa_std'],np.float32(.01))
    norm_face = (bank['raw_gt_face']-bank['face_mean']) / bank['face_std']
    aa_error = float(np.abs(norm_aa-bank['gt_normalized'][...,:141]).max())
    face_error = float(np.abs(norm_face-bank['gt_normalized'][...,141:]).max())
    require(aa_error < 5e-7 and face_error < 5e-7, 'Raw GT/stats normalized bank consistency (not bitwise reparse)')
    lineage = dict(bank_shapes=original['input_shapes'], exact_semantic_rows=semantic, semantic_nonzero=int(np.count_nonzero(bank['sem'])),
        semantic_range=[float(bank['sem'].min()),float(bank['sem'].max())], exact_GT_and_sem_overlaps=len(overlaps),audio_byte_exact_original_E149=True,audio_overlap_differences=audio_overlap_differences,audio_overlap_interpretation='Original bank window audio features differ; preserved and measured, reason not diagnosed, no exact audio continuity claim',
        bank_AA_std_exact_original_float32_floor=True,raw_AA_std_below_floor=int((raw_std < .01).sum()),normalized_AA_max_error=aa_error, normalized_face_max_error=face_error, raw_source_reparsed=False,
        provenance_scope='Byte-bound original package + ten semantic row digests; no cache row re-deserialization or raw source reparse')
    # Compile the exact real sampler preamble, stopping before _velocity_inpaint.
    tree = ast.parse((ROOT/'models/flow_matching.py').read_bytes())
    method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint')
    cut = next(i for i,n in enumerate(method.body) if isinstance(n,ast.FunctionDef) and n.name=='_velocity_inpaint')
    preamble = compile(ast.fix_missing_locations(ast.Module(body=method.body[:cut],type_ignores=[])),str(ROOT/'models/flow_matching.py'),'exec')
    shape = (1,34,192)
    # Actual train-bank values plus a nonrepresentable double residual expose quantization.
    history = (torch.from_numpy(bank['target'][0,0]).unsqueeze(0).double()+2.0**-35).requires_grad_(True)
    condition = make_prefix_inpaint(torch.zeros_like(history),history,20,lookahead_frames=4)
    class PrefixPreambleOptions:
        sample_steps=50
        prefix_condition=True
        @staticmethod
        def _infer_device(model_kwargs,device): return device
    def prefix(gt):
        env = dict(torch=torch,self=PrefixPreambleOptions(),shape=shape,model_kwargs={},
            inpaint_dict=dict(gt=gt,outpainting_mask=condition['outpainting_mask']), progress=False,device=torch.device('cpu'),
            normalize_prefix_condition=normalize_prefix_condition)
        exec(preamble,env)
        return env
    rng = torch.get_rng_state().clone()
    noise_rows = []
    for w in range(5):
        budget()
        torch.manual_seed(144123+w)
        reference = prefix(condition['gt'].detach().float())
        reference_rng = torch.get_rng_state().clone()
        torch.manual_seed(144123+w)
        with OriginalNoise64Boundary(condition['gt'],shape) as boundary:
            actual = prefix(condition['gt'])
        require(torch.equal(torch.get_rng_state(),reference_rng), 'CPU original two draws consume identical RNG')
        require(torch.equal(actual['img'].float(),reference['img']) and torch.equal(actual['noise_for_gt'],reference['noise_for_gt']), 'All original random values exactly preserved')
        require(actual['img'].dtype == torch.float64 and actual['noise_for_gt'].dtype == torch.float32, 'Explicit noise precision boundary')
        normalized = actual['conditional_model_kwargs']['y']['gt']
        require(normalized.dtype==torch.float64 and torch.equal(normalized,condition['gt']), 'Original normalize helper preserves full live history')
        gradient, = torch.autograd.grad(normalized.sum(),history,retain_graph=True)
        require(torch.equal(gradient[:,10:30],torch.ones_like(gradient[:,10:30])) and not torch.count_nonzero(gradient[:,:10]) and not torch.count_nonzero(gradient[:,30:]), 'Actual last20 prefix exact gradient ownership')
        noise_rows.append(dict(window=w,seed=144123+w,CPU_random_draws_and_rng_exact=True,
            history_roundtrip_max_error=float((condition['gt']-condition['gt'].float().double()).abs().max()),
            prefix_dtype=str(normalized.dtype),history_gradient_nonzero=int(torch.count_nonzero(gradient))))
    torch.set_rng_state(rng)
    require(torch.equal(torch.get_rng_state(),rng), 'CPU RNG restored')
    # Actual archived cold trajectory only; continuation uses actual target leaf
    # solely to verify legal support/history ownership, never as generated evidence.
    generated = np.load(ROOT/p['generated_binding']['path'],allow_pickle=False)
    objective_rows = []
    for kind in ('cold_start','self_history'):
        budget()
        if kind=='cold_start':
            prediction = torch.from_numpy(generated).double().requires_grad_(True)
            target = torch.from_numpy(bank['gt_normalized'][0,:60]).unsqueeze(0).double()
            extras={}
        else:
            prediction=torch.from_numpy(bank['gt_normalized'][0,30:70]).unsqueeze(0).double().requires_grad_(True)
            target=prediction.detach().clone()
            ph=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double().requires_grad_(True)
            th=ph.detach().clone().requires_grad_(True)
            # Use real archived nonzero prediction in the first new frame, to
            # probe an actual cross-boundary face derivative through production loss.
            prediction=(prediction+torch.cat((torch.from_numpy(generated[:,:1]).double()-target[:,:1],torch.zeros_like(target[:,1:])),dim=1))
            extras=dict(prediction_history=ph,target_history=th)
        result=compute_rollout_objectives(prediction,target,unit_kind=kind,dt=1/15,amplitude_block_frames=10,
            mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],**extras)
        require(tuple(result['losses'])==COMPONENTS and all(torch.isfinite(v) for v in result['losses'].values()), 'All eight real full-unit objectives')
        counts=[]
        for order in range(4):
            support=rollout_support(kind,order); masks=support['masks']
            require(torch.equal(masks['full'],masks['seam']|masks['interior']) and not (masks['seam']&masks['interior']).any(), 'Exact disjoint support partition')
            counts.append({name:int(mask.sum()) for name,mask in masks.items()})
            require(counts[-1]['full']==(60-order if kind=='cold_start' else 40), 'Full real supervision count')
        ownership=None
        if kind=='self_history':
            hg,tg=torch.autograd.grad(result['losses']['face_velocity'],(ph,th),allow_unused=True)
            require(hg is not None and torch.count_nonzero(hg[:,-1,141:]) and not torch.count_nonzero(hg[:,:-1]) and tg is None, 'Real boundary history connected, target history detached')
            ownership=dict(face_velocity_history_nonzero=int(torch.count_nonzero(hg)),target_history_gradient_is_None=True,
                fixture='True bank target + actual archived first frame for CPU helper ownership only, not new generated trajectory')
        objective_rows.append(dict(kind=kind,shape=list(prediction.shape),support_counts_by_order=counts,
            losses={k:float(v.detach()) for k,v in result['losses'].items()},history_ownership=ownership,
            scope='Archived cold output / continuation CPU contract fixture; no fresh GPU objective evaluation'))
    config=json.loads((ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json').read_bytes())
    trainer_tree=ast.parse((ROOT/'trainers/ddpm_beat_trainer.py').read_bytes())
    forward=next(n for n in ast.walk(trainer_tree) if isinstance(n,ast.FunctionDef) and n.name=='forward')
    backward=next(n for n in ast.walk(trainer_tree) if isinstance(n,ast.FunctionDef) and n.name=='backward_G')
    cfm=dict(forward_float32_coercion_lines=[n.lineno for n in ast.walk(forward) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='float'],
        backward_span=[backward.lineno,backward.end_lineno],cfm_main='1000 * weighted_prediction_mse reduced on original free frame mask',
        original_total='clone(cfm_main) + every original enabled auxiliary term; semantic x0 target and prediction multiply (1+sem)',
        trainer_and_CFM_not_executed=True,real_float64_CFM_parameter_and_BN_review_pending=True,
        bridge='Keep trainer source float32 true inputs/noise/time unchanged; actual field entry losslessly casts to double, time Linear hooks as E275; cast true stats to prediction dtype for physical losses',
        replay='Reuse E265 real public functional_call starting-buffer isolation; validate actual Double BN counters once and restore exact state; no simulated callbacks',
        config_enabled={k:v for k,v in config.items() if k in ('sem_rep','fm_joint_expression_temporal','vel_loss_weight','acc_loss_weight','jerk_loss_weight','x0_rec_weight','temporal_tail_loss_weight','diversity_loss_weight','fm_prefix_loss_free_only')})
    require(len(cfm['forward_float32_coercion_lines'])==3 and config['sem_rep']=='sem', 'Actual original trainer precision/semantic contract')
    elapsed=time.monotonic()-started
    require(not torch.cuda.is_initialized(), 'No GPU initialization through audit imports/helpers')
    for row in p['bindings']+p['project_sources']:
        require(binding(row['path'])==row,'Frozen source/material unchanged after audit');budget()
    outcome=dict(status='PASS_CPU_INPUT_PREFIX_AND_FULL_UNIT_HELPER_CONTRACT',elapsed_seconds=time.monotonic()-started,
        lineage=lineage,noise_and_history_boundary=noise_rows,objectives=objective_rows,CFM_source_contract=cfm,
        std_floor_float32_vs_float64_max_delta=float((torch.from_numpy(bank['aa_std']).clamp_min(.01).double()-torch.from_numpy(bank['aa_std']).double().clamp_min(.01)).abs().max()),
        model_calls=0,parameter_VJPs=0,CUDA_initialized=False,optimizer_updates=0,training_authorized=False,
        original_gate='0/2 unchanged',quality='NOT_EVALUATED',independent_review=False,executed_real_project_leaves=executed,
        adapter_CPU_verified=True,adapter_GPU_verified=False,full_GPU_executor_ready=False)
    ob=save('actual_outcome_v1.json',outcome)
    prior=json.loads((ROOT/'logs/e275_real_rk4_float64_combination_20261014/actual_outcome_v1.json').read_bytes())
    # Explicit arithmetic projection, not a measured multi-window runtime.
    estimate=291.719*4
    save('next_live_gpu_design_v1.json',dict(status='CPU_CONTRACT_READY_GPU_EXECUTOR_IMPLEMENTATION_PENDING',parent_binding=ob,
        adapter_binding=binding(ADAPTER),GPU_budget_issued=False,execution_ready=False,original_cases=p['original_cases'],
        exact_original_sampler_prefix_boundary='Real float32 image draw -> double image before normalization; real known-noise float32 factory; preserve double gt/full history grad',
        GPU_preflight_required=['Exact CUDA noise/RNG parity for both real factories','Actual full joint double CFM eager/recompute terms/552 gradients/BN once','Original full60 and40+20 newly generated objectives, ordinary/checkpoint outputs and all actual scalars','Full parameter weighted vs eight unweighted VJP reference, same 0.125 order and original atol1e-6/rtol1e-4','Model/buffer/mode/RNG restoration, native owned worker/Job/RSS/deadline STOP and physical close receipts'],
        cost_projection=dict(base_singlewindow_owner_seconds=291.719,base_fields=2200,cold_fourwindow_fields=8800,
            self_history_fields=9200,explanation='200 warm calls in ordinary +200 in differentiable path, warm detached/no replay',
            cold_linear_owner_seconds=estimate,self_linear_field_owner_seconds=291.719*9200/2200,
            both_linear_seconds=291.719*18000/2200,CFM_and_live_objective_overhead_not_measured=True,not_a_budget_or_training_throughput=True),
        resource_design=dict(persistent_CPU_gradient_bytes=156042224*16,CUDA_and_RSS_need_graph_budget_review=True,
            no_Adam_construction=True,stream_component_gradients=True,output_cap_bytes=32<<20,
            split_independent_case_workers=True,deadlines_not_extendable=True,native_QPC_STOP_Job_required=True),
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',original_gate='0/2 unchanged'))
    save('author_review_v1.json',dict(status='AUTHOR_CPU_CONTRACT_REVIEW_COMPLETE',outcome_binding=ob,
        protocol_binding=binding(NS+'/protocol_v1.json'),adapter_binding=binding(ADAPTER),
        inspected='All true bank shapes/dtypes/finites/stats/GT-sem overlaps/10 sem digests, original E149 audio lineage and measured audio overlap differences; exact production AST prefix and helpers, full-unit losses/support and history ownership',
        no_mock_network=True,no_actual_model_or_CFM_execution=True,no_fresh_rollout_or_parameter_equivalence_claim=True,
        independent_review=False,original_gate='0/2 unchanged',GPU_budget_issued=False))
    print(json.dumps(dict(status=outcome['status'],seconds=outcome['elapsed_seconds'],model_calls=0,CUDA_initialized=False)))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']: prepare()
    elif sys.argv[1:]==['--run']: run()
    else: print('DESCRIBE_ONLY_CPU_CONTRACT_AUDIT')
