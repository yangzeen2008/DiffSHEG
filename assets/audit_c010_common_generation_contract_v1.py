# -*- coding: utf-8 -*-
"""Read frozen source and actual saved arrays; never import Torch or a model."""
from pathlib import Path
import ast,hashlib,json,sys,time
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_common_generation_contract_20261021';OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021';START=time.monotonic()


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=ROOT/p
    assert path.stat().st_size<16<<20
    return dict(path=p,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<120 and not (OUT/'STOP.json').exists()
    assert psutil.Process().memory_info().rss<512<<20


def method(path,cls,name):
    source=(ROOT/path).read_text('utf8');tree=ast.parse(source)
    parent=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    node=next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return node,ast.unparse(node)


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>512<<20
    token=read('logs/e580_matched_recipe_pilot_retry1_20261020/run_consumed_v1.json');check(token['plan_binding']);launch=read(token['plan_binding']['path'])
    paths=['models/flow_matching.py','utils/rollout_stage0.py','utils/window_stitching.py','datasets/beat.py',
           'datasets/beat_bvh_layout.py','assets/e580_paired_recipe_gpu_worker_v2.py']
    inputs=[bind('assets/audit_c010_common_generation_contract_v1.py'),token['plan_binding'],bind(OLD+'/CPU_plan_v1.json')]
    for p in paths:
        b=next(b for b in launch['source_bindings'] if b['path']==p);check(b);inputs.append(b)
    # Contract statements below are matched against executable AST, not comments.
    train_node,train=method('models/flow_matching.py','FlowMatching','training_losses')
    sample_node,sample=method('models/flow_matching.py','FlowMatching','sample_with_inpaint')
    required_train=['xt = (1.0 - t_expand) * x0 + t_expand * x1','target_v = x1 - x0','x0_pred = xt - t_expand * model_output']
    required_sample=['times = torch.linspace(1.0, 0.0, steps + 1, device=device)','d_t = t_next - t_curr',
                     'img = img + d_t / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)']
    for s in required_train:assert s in train,s
    for s in required_sample:assert s in sample,s
    assert isinstance(sample_node.body[-1],ast.Return) and ast.unparse(sample_node.body[-1].value)=='img'
    export=ast.unparse(ast.parse((ROOT/'assets/e580_paired_recipe_gpu_worker_v2.py').read_text('utf8')))
    assert "arrays = {'committed': output['committed'].detach().cpu().numpy()}" in export
    config=[]
    for b in launch['variant_bindings']:
        check(b);inputs.append(b);c=read(b['path'])['configuration'];config.append(c)
        for k,v in dict(fm_solver='rk4',fm_sample_steps=50,fm_transition_blend=0,fm_rotation_speed_limit_deg=0,
                        fm_rotation_smoothing_strength=0,fm_prefix_condition=True,fm_prefix_frames=20,fm_future_lookahead_frames=4,
                        pose_fps=15,n_poses=34,split_pos=141,net_dim_pose=192,axis_angle=True,rot_6d=False,pose_norm=True).items():assert c[k]==v,(k,c[k])
    old=read(OLD+'/CPU_plan_v1.json');check(old['stats_binding']);inputs.append(old['stats_binding'])
    with np.load(ROOT/old['stats_binding']['path'],allow_pickle=False) as z:
        mean=z['aa_mean'].astype(float);std=np.maximum(z['aa_std'].astype(float),.01)
    assert mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all()
    OUT.mkdir();save('plan_v1.json',dict(CPU_seconds=120,RSS_limit_bytes=512<<20,model_loading=False,new_generation=False,
        source_contract_scope='AST plus frozen source SHA; not a new integration run.',array_scope='All six step240 captures, all four saved windows, prefix/mask/committed equality.',
        baseline_scope='Two preselected historical principal-v5 configuration files and checkpoint file identity only; no weight loading or quality acceptance.'))
    captures=[]
    for c in old['captures']:
        budget();check(c['binding']);inputs.append(c['binding'])
        with np.load(ROOT/c['binding']['path'],allow_pickle=False) as z:
            a={k:z[k].copy() for k in z.files}
        assert set(a)=={'committed'}|{f'{name}_{i}' for name in ('window','prefix','mask') for i in range(4)}
        assert a['committed'].shape==(8,60,192) and c['step']==240
        for i in range(4):
            w,p,m=(a[f'{name}_{i}'] for name in ('window','prefix','mask'))
            assert w.shape==p.shape==m.shape==(8,34,192) and m.dtype==np.bool_
            assert np.isfinite(w).all() and np.isfinite(p).all()
            expected=np.zeros_like(m)
            if i:
                expected[:,:20]=True
                assert np.array_equal(p[:,:20],a[f'window_{i-1}'][:,10:30])
                assert np.count_nonzero(p[:,20:])==0
            else:assert np.count_nonzero(p)==0
            assert np.array_equal(m,expected) and np.array_equal(w[m],p[m])
        reconstructed=np.concatenate([a['window_0'][:,:30]]+[a[f'window_{i}'][:,20:30] for i in (1,2,3)],axis=1)
        assert np.array_equal(reconstructed,a['committed'])
        assert c['counts']['forward_network_calls']==800 and c['counts']['rk4_steps_per_window']==50
        captures.append(dict(recipe=c['recipe'],seed=c['seed'],sources=8,committed_exact_window_concatenation=True,
             prefix_exact_previous_committed_tail=True,mask_and_hard_clamp_exact=True,first_prefix_empty=True,
             lookahead_30_to34_not_committed=True,recorded_forwards=800,recorded_RK4_steps_per_window=50))
    # Existing 48 FK verification provides end-to-end denormalization -> frozen display-quaternion parity.
    motion=read('logs/c010_all_existing_temporal_motion_20261021/result_v1.json')
    assert motion['generated_trajectories']==48 and motion['max_geometry_quaternion_matrix_error']<1e-10
    inputs.append(bind('logs/c010_all_existing_temporal_motion_20261021/result_v1.json'))
    fields=('axis_angle','axis_angle_convention','axis_angle_stats_id','pose_fps','n_poses','split_pos','net_dim_pose',
            'fm_prefix_condition','fm_future_lookahead_frames','pose_norm','num_layers','latent_dim','no_clip','no_eff','PE')
    historical=[('E9','beat_FM_aa_principal_v5_full_lr_control_v1','ckpt_e009.tar'),
                ('v5-A','beat_FM_aa_principal_v5_temporalA_local_pilot_v1','ckpt_e004.tar')]
    baselines=[]
    for label,directory,filename in historical:
        path=f'checkpoints/beat/{directory}/local_config.json';cfg=read(path);inputs.append(bind(path));p=ROOT/f'checkpoints/beat/{directory}/model/{filename}';s=p.stat()
        compared={k:dict(current=config[0].get(k),historical=cfg.get(k),same=config[0].get(k)==cfg.get(k)) for k in fields}
        mismatches=[k for k,v in compared.items() if not v['same']]
        baselines.append(dict(label=label,config_binding=bind(path),checkpoint_path=p.relative_to(ROOT).as_posix(),checkpoint_stat=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,device=s.st_dev,inode=s.st_ino),
             configuration_comparison=compared,configuration_mismatches=mismatches,
             candidate_for_strict_load_check=not mismatches,strict_tensor_load_verified=False,checkpoint_raw_SHA_verified_this_run=False,
             current_source_checkpoint_behavior_equivalence_verified=False,quality_accepted=False,
             note='Metadata-compatible candidate only; historical checkpoint quality and current expression-condition semantics require separate evidence.'))
    assert not any(k in sys.modules for k in ('torch','models','trainers'))
    for b in inputs:check(b)
    save('result_v1.json',dict(status='COMMON_CONTRACT_CHECKS_PASS_QUALITY_REMAINS_UNRESOLVED',input_bindings=inputs,
        training_source=dict(path='models/flow_matching.py',line=train_node.lineno,last_line=train_node.end_lineno,statements=required_train),
        sampling_source=dict(path='models/flow_matching.py',line=sample_node.lineno,last_line=sample_node.end_lineno,statements=required_sample,return_value='img'),
        math_interpretation='x_t=(1-t)x_data+t*x_noise, target=x_noise-x_data, sampling t1->t0 with negative dt; convention is internally consistent.',
        export_is_terminal_sample_not_velocity_source_contract=True,saved_capture_checks=captures,
        exact_committed_frame_map=[dict(window=0,start=0,end=30)]+[dict(window=i,start=20,end=30) for i in (1,2,3)],
        normalization=dict(axis_angle_mean_shape=[141],std_floor=.01,gesture_channels=[0,141],face_channels=[141,192],
                           existing48_display_rotation_parity=motion['max_geometry_quaternion_matrix_error'],axis_angle_clipping_applied=False),
        historical_baseline_candidates=baselines,
        limitations=['No real model or ODE was rerun; per-substep integration states were not exported, so numerical solver accuracy is not independently established.',
                     'Capture equality checks do not establish semantic naturalness, convergence or full model correctness.',
                     'Matching selected configuration fields does not prove tensor compatibility, source behavior equivalence or mature baseline quality.',
                     'No cause is declared repaired; no instruction to automatically extend training.'],
        inputs_unchanged=True,elapsed_seconds=time.monotonic()-START,RSS_bytes=psutil.Process().memory_info().rss,
        model_loads=0,CUDA_imports=0,new_model_calls=0,new_updates=0,holdout_reads=0,render_calls=0))
    print(json.dumps(dict(status='COMMON_CONTRACT_CHECKS_PASS_QUALITY_REMAINS_UNRESOLVED',captures=len(captures),baselines=[dict(label=b['label'],mismatches=b['configuration_mismatches']) for b in baselines],elapsed_seconds=time.monotonic()-START)))


if __name__=='__main__':main()
