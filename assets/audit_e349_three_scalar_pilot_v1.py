# -*- coding: utf-8 -*-
"""Current E346 covectors reviewed against fixed old48 coordinate vectors."""
from pathlib import Path
import ast,hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,subprocess,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e349_three_scalar_pilot_v1 as p
SOURCE='assets/audit_e349_three_scalar_pilot_v1.py';COMPLETE='COMPLETE_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE'

def physical_leaves(protocol,budget):
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical-conversion package');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in ('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py'):p.require(path in rows,'Actual original physical leaf bound');leaves[path[:-3].replace('/','.')]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(rows[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Only original physical leaves');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())

def preflight_child():
    p.common.framework_free();start=time.monotonic();protocol=p.load('protocol_v1.json');p.check(protocol)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);p.require(time.monotonic()-start<40 and peak<2<<30 and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Real physical CPU preflight only; no model or CUDA')
    physical_leaves(protocol,budget);mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large anchor/checkpoint stable; full SHA bound during preparation and again at runtime')
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    p.require(len(raw)==13 and hashlib.sha256(raw['fixed_candidate_committed'].tobytes(order='C')).hexdigest()==protocol['fixed_output_sha256'],'All archived current-point arrays and committed SHA')
    with np.load(ROOT/mats['output_normals'],allow_pickle=False) as z:q=z['normals'].copy()
    from assets.pilot_scalar_e349_v1 import scalar
    prediction=torch.from_numpy(raw['fixed_candidate_committed']).requires_grad_(True);checks=[]
    for spec in protocol['metric_specs']:
        budget();value=scalar(prediction,bank,spec['metric']);normal=torch.autograd.grad(value,prediction)[0].detach().numpy();expected=q[spec['normal_index']];error=float(np.abs(normal-expected).max());tol=1e-10+1e-8*float(np.abs(normal).max())
        p.require(hashlib.sha256(expected.tobytes(order='C')).hexdigest()==spec['normal_sha256'] and error<=tol and abs(float(value.detach())-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']),'Original scalar helper and CPU20-bank selected row agree')
        checks.append(dict(label=spec['label'],metric=spec['metric'],scalar=float(value.detach()),output_normal_error=error,tolerance=tol,output_normal_nonzero=bool(np.any(normal))))
    from assets.scalar_parameter_review_e349_v1 import geometry
    known=p.read(mats['known48']);G=np.asarray(known['parameter_Gram48']);control=geometry(np,G,G[:,45:48],G[45:48,45:48],p.require)
    p.require(all(v==48 for v in control['joint_rank_sensitivity'].values()) and max(map(abs,control['outside_fixed48_squared_norm_fractions']))<1e-8,'Measured duplicate-coordinate control adds no span')
    budget();b=p.save('real_physical_CPU_preflight_v1.json',dict(status='PASS_THREE_REAL_SCALARS_AND_CPU_NORMAL_BANK_PREFLIGHT',checks=checks,three_scalars_checked=True,three_full11520_output_normals_checked=True,archived_E346_arrays=13,fixed48_duplicate_rank_control=control['joint_rank_sensitivity'],CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,no_live_parameter_graph_or_backward_validated=True))
    print(json.dumps(dict(status='PASS_REAL_PHYSICAL_CPU_PREFLIGHT',binding=b)),flush=True)

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'CPU_review_plan_v1.json').exists() and not (p.OUT/'run_consumed_v1.json').exists(),'Fresh startup before GPU')
    knownpath=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='known48');known=p.read(knownpath);old=p.read('logs/e346_joint55_fixed_point_20261018/materialization_plan_v1.json');big=old['big_files'][:48];design=old['inputs']['design']['binding']['path']
    p.require(len(big)==48 and len({x['binding']['path'] for x in big})==48 and all(x['binding']['bytes']==1248337792 for x in big),'Raw42 and six extra old fixed vectors, no old anchor displacement')
    for row in big:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Old fixed-vector file stable; full SHA at actual CPU review')
    design_spec=p.read(design)['spec'];p.require([x['role'] for x in big[:42]]==design_spec['basis_order'] and design_spec['region_order']==known['basis_labels'][:42],'Raw42 recovery order and canonical fixed48 vector layout')
    text=(ROOT/p.SOURCE).read_text('utf8');baseline=(ROOT/'assets/probe_e340_three_face_floors_parameter_v1.py').read_text('utf8');tree=ast.parse(text)
    forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_')];p.require(not forbidden,'No optimizer/update callback in GPU executor')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:p.require(text[text.index(begin):text.index(end,text.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Actual full-map export and source/RNG/object restoration unchanged')
    p.require(text.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and text.count("mode='normal'")==1 and text.count("mode='checkpoint'")==1 and "model_class(opt=opt" in text and "Every archived E346 committed/window/prefix/mask exact" in text and "P=physical_scalar(committed,bank,spec['metric'])" in text,'Real full-reference, live-history reverse path and exact current-anchor parity required')
    # Never import a model for startup. Execute the real physical module in a
    # fresh CPU process, then close the original native process handle.
    unused,unused,closer,unused=p.helpers();proc=None;closed=None
    try:
        with (p.OUT/'physical_preflight_stdout.txt').open('xb') as out,(p.OUT/'physical_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-child'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=45)
        p.require(proc.returncode==0,'Actual physical-module CPU startup preflight')
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original physical CPU preflight handle closed')
    paths=dict(known48=knownpath,design=design)
    cp=p.save('CPU_review_plan_v1.json',dict(status='FROZEN_CURRENT3_VS_FIXED48_FULL51_MAP_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],inputs={k:p.snapshot(v) for k,v in paths.items()},big_files=big,CPU_seconds=180,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,BLAS_threads=4,expected_parameter_coordinates=156042224,expected_full_files=51,expected_full_stream_bytes=63665227392,fresh_parameter_finite_difference_checks_available=False,old48_vectors_are_not_current_E346_covectors=True,all_original173_1440_and_upper_guards_retained=True))
    b=p.save('prepared_review_v1.json',dict(status='PASS_THREE_E346_SCALAR_EXECUTOR_CPU_PREFLIGHT',CPU_plan_binding=cp,physical_preflight_binding=p.snapshot(p.NS+'/real_physical_CPU_preflight_v1.json')['binding'],original_physical_CPU_process_handle_close=closed,full_export_and_restoration_blocks_unchanged=True,actual_parameter_pullback_is_existing_real_primitive=True,all48_old_file_identities_checked=True,full51_file_hashes_deferred_to_actual_runtime=True,fresh_GPU_host_disk_inventory_pending=True,CPU_readiness_not_live_GPU_or_parameter_validation=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0))
    print(json.dumps(dict(status='PASS_E349_EXECUTOR_CPU_PREPARED',binding=b)),flush=True)

def main():
    p.common.framework_free();started=time.monotonic();plan=p.load('CPU_review_plan_v1.json');protocol=p.load('protocol_v1.json');pipeline=p.load('pipeline_deadline_v1.json');o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();begin=clock.sample();descriptor=pipeline['descriptor'];deadline=min(begin['tick']+180*begin['frequency_hz'],descriptor['owner_start_tick']+860*begin['frequency_hz'])
    def phase_budget():p.require(qpc.require_domain(descriptor,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'CPU180 within owner860, STOP')
    phase_budget();p.require(o['status']==w['status']==COMPLETE and not o['errors'],'Actual GPU diagnostic completed');clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original GPU resources closed before CPU')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['protected']+list(plan['inputs'].values()):p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed large source remains stable after worker full hashes')
    p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen actual CPU reviewer')
    phases=w['phase_receipts'];restored=phases[-1];p.require(p.load('restoration_receipt_v1.json')==restored and restored['source_state_before']==restored['source_state_after']==protocol['derived_encoder_hash'] and restored['execution_before']==restored['execution_after'] and restored['original_objects_restored'] and restored['source_restored'] and restored['anchor_state_unchanged'],'Source bytes/RNG/options/objects restored')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),4000) and w['parameter_VJPs']==3 and len(w['records'])==5 and len(w['gradient_maps'])==3 and len(phases)==4,'Exactly two forwards and three native parameter pullbacks')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(plan['BLAS_threads'])
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.scalar_parameter_review_e349_v1 import stream,geometry
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        phase_budget();peak=max(peak,proc.memory_info().rss);p.require(peak<2<<30 and 'torch' not in sys.modules,'CPU-only full-coordinate review2GiB')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};known=p.read(mats['known48']);layout=w['named_layout'];p.require(layout==known['named_layout'] and len(layout)==552 and sum(x['count'] for x in layout)==156042224,'All original tensor coordinates and order')
    p.require(p.snapshot(w['raw_binding']['path'],budget)['binding']==w['raw_binding'],'Actual raw parity/cotangent archive SHA')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:archive={k.replace('fixed_candidate','complete_condition_ordinary',1):z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/mats['output_normals'],allow_pickle=False) as z:q=z['normals'].copy()
    p.require(len(raw)==32 and len(archive)==13,'Exactly all forward arrays and three paired output normals')
    for key,value in archive.items():p.require(np.array_equal(raw[key],value) and np.array_equal(raw[key.replace('ordinary','checkpoint',1)],value),'Every current-anchor ordinary/checkpoint/window/prefix/mask equals E346 archive')
    new=[];normal_checks=[]
    for m,phase,spec,label,retain in zip(w['gradient_maps'],phases[:3],protocol['metric_specs'],protocol['metric_order'],protocol['VJP_retain_graph']):
        receipt=p.load(label+'_map_receipt_v1.json');p.require(m['label']==phase['method']==label and receipt['gradient_map']==m and receipt['named_layout']==layout and receipt['temporary_anchor_hash']==protocol['temporary_anchor_hash'] and receipt['B1_hash']==protocol['B1_hash'] and not receipt['admitted'] and phase['metric_spec']==spec and phase['retain_graph']==retain,'Ordered durable map receipts and common current anchor')
        qb=raw[label+'_bank_output_cotangent'];qd=raw[label+'_direct_output_cotangent'];error=float(np.abs(qb-qd).max());tol=1e-10+1e-8*float(np.abs(qd).max());p.require(np.array_equal(qb,q[spec['normal_index']]) and error<=tol and abs(phase['metric_value']-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']) and phase['internal_prefix_grad_flags']==[False,True,True,True],'Every bank/GPU normal and native scalar; live generated history')
        normal_checks.append(dict(metric=spec['metric'],output_normal_error=error,tolerance=tol,scalar_value=phase['metric_value']));new.append(dict(role=label,binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']))))
    measured=stream(np,ROOT,plan['big_files']+new,layout,plan['chunk_coordinates'],budget,p.require);products=measured['products'];H=products[48:51]
    for i,m in enumerate(w['gradient_maps']):p.require(measured['named_digests'][i]==m['named_digest'] and math.isclose(float(H[i,i]),math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-6,rel_tol=1e-8),'Full named-coordinate hashes and actual exported branch norms')
    unused,C=coefficient_matrices(p.read(plan['inputs']['design']['binding']['path'])['spec'],np);cross=np.vstack([C@products[:42],products[42:48]]);geom=geometry(np,known['parameter_Gram48'],cross,H,p.require);budget()
    manifest=p.save('fixed48_plus_current3_parameter_information_v1.json',dict(status='ACTUAL_FIXED48_REFERENCE_AND_CURRENT_E346_THREE_COVECTORS',fixed_reference_anchor_hash=known['anchor_hash'],current_gradient_anchor_hash=protocol['temporary_anchor_hash'],B1_hash=protocol['B1_hash'],named_layout=layout,fixed48_labels=known['basis_labels'],current3_metrics=[x['metric'] for x in protocol['metric_specs']],current3_maps=w['gradient_maps'],fixed48_to_current3_inner_products=cross.tolist(),current3_Gram=H.tolist(),geometry=geom,old48_not_relinearized_or_relabelled=True,new_parameter_points=0,training_authorized=False))
    report=dict(status='PASS_THREE_E346_SCALAR_PARAMETER_MAPS_FULL_CPU_REVIEW',parameter_information_manifest_binding=manifest,current_gradient_anchor_hash=protocol['temporary_anchor_hash'],fixed48_reference_anchor_hash=known['anchor_hash'],B1_hash=protocol['B1_hash'],gradient_maps=w['gradient_maps'],named_layout=layout,normal_and_scalar_checks=normal_checks,old48_parameter_cross_products=cross.tolist(),new3_parameter_cross_products=H.tolist(),geometry=geom,all51_full_input_SHAs_verified=True,fully_read_input_bytes=measured['bytes_read'],complete_parameter_coordinates=measured['coordinates'],fresh_parameter_finite_difference_checks_available=False,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak,actual_stage_costs=w['records'],native_worker_exit=exit_fact,original_GPU_resources_closed=True,original_source_state_and_objects_restored=True,new_current_anchor_parameter_covectors=3,actual_field_calls_per_network=4000,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,all_original173_metrics_and1440_floor_plus_upper_guards_retained=True,does_not_certify_a_new_point_or_full_quality=True,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    budget();print(json.dumps(dict(status=report['status'],binding=p.save('author_review_v1.json',report),seconds=report['CPU_seconds'])),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight-child']:preflight_child()
    elif sys.argv[1:]==['--run']:main()
