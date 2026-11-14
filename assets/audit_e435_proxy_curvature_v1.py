# coding: utf-8
"""Bounded CPU audit of curvature in the SAME E434 saved output proxy."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e433_saved_output_proxy_v1 as prior
c=prior.c;SOURCE='assets/audit_e435_proxy_curvature_v1.py';HELPER='assets/proxy_curvature_e435_v1.py'
NS='logs/e435_proxy_curvature_audit_20261019';OUT=ROOT/NS
PRE='logs/e434_existing_output_proxy_review_20261019/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E435_NONCE')==token['nonce'],'Owned CPU audit')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint/parameter-map opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No network or CUDA')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    old=prior.load('CPU_plan_v1.json');get=lambda k:read(old['inputs'][k]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=get('model');source=get('original_protocol');gate=read(PRE+'metric_and_primitive_diagnostics_v1.json')['original_evaluator_diagnostics'];failure=read(PRE+'proxy_curvature_and_guard_failures_v1.json');details=read(PRE+'metric_and_primitive_diagnostics_v1.json')
    bank=archive(old['inputs']['bank']['binding']['path']);anchor=archive(old['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'];proxy=archive(plan['saved_proxy']['binding']['path'])['output_proxy_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(source,budget)
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS,rollout_support
    from assets.saved_direction_protection_e383_v2 import scipy_geometry
    from assets.proxy_curvature_e435_v1 import decompose,value_core,linear_core,residuals
    groups,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);native={r['metric']:r for r in model['native173_original_direct_guards']}
    chosen=[r['original_side_index']//2 for r in failure['physical_failed_sides']];spans=sorted({tuple(map(int,model['primitive_rows'][i]['key'].split('/')[-1].split(':'))) for i in chosen if model['primitive_rows'][i]['family']=='amplitude_energy' and model['primitive_rows'][i]['key'].startswith('gesture')})
    first=value_core(np,torch,anchor,truth,bank,spans,budget);second=value_core(np,torch,proxy,truth,bank,spans,budget)
    # This is the observed displacement between stored outputs, not a new point
    # or acquired network direction. Reuse analytic physical-coordinate calculus.
    geometry=scipy_geometry(np,Rotation,anchor,proxy-anchor,truth,bank,budget,c.require);linear=linear_core(np,geometry)
    masks={i:{k:v.numpy().copy() for k,v in rollout_support('cold_start',i)['masks'].items()} for i in range(4)}
    data=archive(old['inputs']['arrays']['binding']['path']);coefficients=get('candidate')['x'];oldfail={r['original_side_index'] for r in get('exact_candidate')['retained_side_violations']};rows=[];raw={}
    for index in chosen:
        budget();m=model['primitive_rows'][index];guard=native.get(m['lineage'].get('native'));a,b,d,n=residuals(np,m,guard,first,second,linear,groups,faces,masks)
        slope=sum((F(float(data['primitive_response'][index,j]))*F(coefficients[j]) for j in range(23)),F(0));stored1=details['all5985_primitive_comparisons'][index]['physical_output_proxy_value']
        result=decompose(a,b,d,n,m['base'],stored1,slope,budget)
        # Numeric parity checks do not relax any scientific bound. Exact debt
        # accounting below uses serialized values and rational arithmetic.
        for actual,want in ((result['pieces_float']['anchor_exact_residual_energy'],m['base']),(result['pieces_float']['proxy_exact_residual_energy'],stored1)):
            c.require(abs(actual-want)<=1e-10+1e-9*abs(want),'Original native/residual numeric parity')
        upper=F(D(m['upper_exact']));affine_excess=F(m['base'])+slope-upper;physical_excess=F(stored1)-upper
        total=F(result['pieces_exact']['observed_proxy_minus_exact_affine']['numerator'])/int(result['pieces_exact']['observed_proxy_minus_exact_affine']['denominator'])
        c.require(physical_excess==affine_excess+total and physical_excess>0,'Exact upper-side debt balance')
        result.update(primitive_index=index,key=m['key'],family=m['family'],coordinate_map='linear_face_before_float_rounding' if 'face_' in m['key'] or m['key'].startswith('face_temporal') else 'SO3_Exp_Log',original_side_index=2*index,also_original_exact9_boundary_failure=2*index in oldfail,original_upper_exact=m['upper_exact'],affine_excess_exact=dict(numerator=str(affine_excess.numerator),denominator=str(affine_excess.denominator)),physical_excess_exact=dict(numerator=str(physical_excess.numerator),denominator=str(physical_excess.denominator)),affine_excess_float=float(affine_excess),physical_excess_float=float(physical_excess),physical_lineage=m['lineage'])
        rows.append(result)
        for label,value in [('anchor_residual',a),('proxy_residual',b),('analytic_projected_residual',d)]:raw[f'{label}_{index}']=value.astype(np.float64).reshape(-1).copy()
    branches=[]
    for entry in failure['newly_failed_previously_passing_native_metrics']:
        key=entry['metric'];guard=native[key];branch=dict(metric=key,kind=guard['kind'])
        if guard['kind']=='native_absolute_amplitude_error':
            parts=key.split('/');span=guard['span'];kind=guard['amplitude_kind'];group=guard['group'];block=span[0]//10
            def amplitude(point):
                metric=gate['metrics'][point];am=metric['full_unit_amplitude']['prediction'] if parts[1]=='full' else metric['amplitude']['prediction'][block];return am[kind][group]
            a0,a1=amplitude('anchor_E346'),amplitude('fixed_candidate');target=guard['target_amplitude'];s0=int(a0>target)-int(a0<target);s1=int(a1>target)-int(a1<target)
            c.require(a0==guard['current_amplitude'] and s0==guard['current_abs_sign'],'Original amplitude branch replay')
            branch.update(anchor_amplitude=a0,proxy_amplitude=a1,target_amplitude=target,anchor_abs_sign=s0,proxy_abs_sign=s1,endpoint_abs_branch_changed=s0!=s1,primitive_keys=[f'{kind}/{group}/{span[0]}:{span[1]}'])
        elif guard['kind']=='native_maximum_adjacent_angle':
            endpoints=np.array(guard['committed_endpoints'])-1;ids=guard['group_indices'];actives=[]
            for point,core in [('anchor_E346',first),('fixed_candidate',second)]:
                block=core['angle'][endpoints][:,ids];value=float(block.max());c.require(value==gate['profiles'][point][key],'Original native peak value replay')
                actives.append([dict(frame_to=int(endpoints[i]+1),joint_index=int(ids[j])) for i,j in np.argwhere(block==value)])
            branch.update(anchor_active_cells=actives[0],proxy_active_cells=actives[1],endpoint_active_set_changed=actives[0]!=actives[1],failed_primitive_keys=[r['key'] for r in failure['physical_failed_sides'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']])
        else:
            c.require(guard['kind']=='native_component_MSE','Declared native branches only');branch.update(smooth_residual_energy=True,primitive_keys=[key])
        branch['intermediate_path_branch_behavior_not_observed']=True;branches.append(branch)
    c.require(len(rows)==16 and len(branches)==12,'Exactly existing16 physical failures and12 new native failures')
    with (OUT/'observed_residuals_and_analytic_projections_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
    raw_binding=c.snapshot(NS+'/observed_residuals_and_analytic_projections_v1.npz',budget)['binding']
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E435_EXISTING_PROXY_EXACT_CURVATURE_ACCOUNTING',raw_residual_binding=raw_binding,physical_failure_decompositions=rows,new_native_failure_branch_reviews=branches,minimum_anchor_principal_log_pi_margin=geometry['minimum_log_pi_margin'],all_exact_debt_identities_passed=True,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,parameter_map_open_attempts=attempts,original_quality='147/173_NOT_REEVALUATED',new_output_proxy_points=0,new_parameter_points=0,new_AD_calls=0,new_GPU_calls=0,new_solves=0,new_updates=0))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only curvature audit');scope=read(PRE+'next_CPU_proxy_curvature_scope_v1.json');old=prior.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope SHA')
    paths=[PRE+'next_CPU_proxy_curvature_scope_v1.json']+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]+[r['binding']['path'] for r in old['inputs'].values()]
    for r in old['sources']+old['protected']+list(old['inputs'].values()):c.verify(r)
    extra=[SOURCE,HELPER,'assets/saved_direction_protection_e383_v2.py']
    for path in extra:
        tree=ast.parse((ROOT/path).read_bytes())
        if path!=extra[-1]:c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog') for n in ast.walk(tree)),'No AD/solver/update call in audit')
    OUT.mkdir();save('CPU_plan_v1.json',dict(inputs=[c.snapshot(p) for p in dict.fromkeys(paths)],sources=old['sources']+[c.snapshot(p) for p in extra],protected=old['protected'],saved_proxy=c.snapshot(scope['saved_proxy_binding']['path']),worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Parent110sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E435_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Curvature audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E435_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E435_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='PASS_E435_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E435_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
