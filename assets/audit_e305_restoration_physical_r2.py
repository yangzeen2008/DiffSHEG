# -*- coding: utf-8 -*-
"""Bound actual all42 merit collector: preflight and complete-map CPU review."""
from pathlib import Path
import ast,hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e305_restoration_physical_v1 as p
SOURCE='assets/audit_e305_restoration_physical_r2.py'
def main(mode):
    protocol=p.load('protocol_v1.json');p.check(protocol)
    if mode=='prepare':
        p.require(not (p.OUT/'run_consumed_v1.json').exists(),'First collection only')
        tree=ast.parse((ROOT/p.SOURCE).read_bytes());old=ast.parse((ROOT/'assets/probe_e301_multigroup_physical_v1.py').read_bytes())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)};prior={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)}
        p.require(protocol['whole_case_seconds']==1800 and protocol['authorization_required_before_run'] and protocol['owner_seconds']==1800,'New whole case30min contract, old source preserved')
        forbidden=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr in ('step','backward','Adam','SGD','add_','clip_grad_norm_')];p.require(not forbidden,'No optimizer or source parameter mutation')
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_reparametrize_module']
        p.require(len(calls)==1 and {k.arg:ast.literal_eval(k.value) for k in calls[0].keywords}==dict(tie_weights=True,strict=True),'Native exact full temporary parameter/buffer state')
        for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
        projection='assets/propose_e305_restoration_v1.py';compile((ROOT/projection).read_bytes(),projection,'exec')
        plan=dict(status='FROZEN_ALL42_RESTORATION_PARAMETER_REVIEW_BEFORE_RESULTS',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
            output_abs=1e-10,output_rel=1e-8,scalar_abs=1e-12,scalar_rel=1e-9,full_coordinates=936253344,CPU_seconds=240,CPU_RSS_bytes=2<<30,
            actual_model_calls=6400,parameter_VJPs=6,optimizer_updates=0,quality='NOT_EVALUATED',training_admitted=False,
            proposal_source_binding=p.snapshot(projection)['binding'],proposal_rule='One unique minimum-norm delta satisfying six m dot delta <= -2M at the archived rejected anchor. Enumerate64 mathematical active sets, normalized Gram lstsq rcond1e-12. Native all42 intervals, no search or iterations.',
            proposal_primal=1e-9,proposal_dual=1e-10,proposal_system=1e-9,proposal_complementarity=1e-9,coordinate_abs=1e-12,coordinate_rel=1e-10,
            proposal_CPU_seconds=240,proposal_RSS_bytes=2<<30,proposal_output_bytes=2<<30,
            finite_rule='Only one corrected real point and unchanged original B1; original42 direct amplitude and173 versus baseline and archived original CFM, zero scientific tolerance. Any regression STOP; no optimizer commit.',finite_field_calls=1600)
        p.save('CPU_review_plan_v1.json',plan);print(json.dumps(dict(status='PASS_PREPARED_6400_ALL42_SIX_ACTUAL_VJPS',parent_AST_equivalent=True,optimizer_updates=0)));return
    from assets import development_sampling_qpc_contract_e305_v1 as shared_qpc
    pipeline=p.load('pipeline_deadline_v1.json');shared_clock=shared_qpc.clock_module().NativeQPC()
    def total_budget():p.require(shared_qpc.require_domain(pipeline['descriptor'],shared_clock.sample())<pipeline['descriptor']['owner_deadline_tick'],'Original30min whole case includes collector CPU map review')
    total_budget()
    started=time.monotonic();plan=p.load('CPU_review_plan_v1.json');p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'],'Frozen actual CPU review')
    outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json')
    p.require(outcome['status']==worker['status']=='COMPLETE_ALL42_SIX_RESTORATION_PHYSICAL_VJPS_ZERO_UPDATE' and not outcome['errors'],'Actual full worker completed')
    c=outcome['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and outcome['result']['parent_popen_close']['physical_handle_closed'],'Owned native handles closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(worker)
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')},total_budget)
    p.require(worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),6400) and len(worker['records'])==8 and worker['parameter_VJPs']==6 and worker['optimizer_updates']==0 and not worker['optimizer_created'],'Exact actual calls and six full VJPs')
    final=worker['phase_receipts'][-1];p.require(final['source_restored'] and final['source_state_before']==final['source_state_after']==protocol['derived_encoder_hash'] and final['execution_before']==final['execution_after'] and final['anchor_state_unchanged'] and final['original_objects_restored'],'Exact source/object/execution restoration')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        total_budget()
        peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-started<240 and peak<2<<30 and not torch.cuda.is_initialized(),'Bounded CPU review')
    materials={r['role']:r['binding']['path'] for r in protocol['materials']}
    p.require(p.snapshot(worker['raw_binding']['path'])['binding']==worker['raw_binding'],'Frozen32 actual forward/q arrays')
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    with np.load(ROOT/materials['anchor_raw'],allow_pickle=False) as f:anchor=f['six_full_group_proposed_point'].copy()
    suffix=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    expected={phase+'_'+s for phase in ('complete_condition_ordinary','complete_condition_checkpoint') for s in suffix}|{g+'_output_cotangent' for g in protocol['VJP_order']}
    p.require(set(raw)==expected and len(raw)==32 and np.array_equal(raw['complete_condition_ordinary_committed'],anchor),'All actual archived candidate60 and32 arrays')
    for s in suffix:p.require(np.array_equal(raw['complete_condition_ordinary_'+s],raw['complete_condition_checkpoint_'+s]),'All13 ordinary/checkpoint actual arrays identical')
    # Bound native physical conversion leaves; no model constructors on CPU.
    bound={r['binding']['path']:r for r in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh actual conversion module');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound physical source only');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.finite_activity_restoration_e303_v1 import activity_restoration_merits
    with np.load(ROOT/materials['bank'],allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    x=torch.from_numpy(anchor).requires_grad_(True);gr,fa=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    rotations,face=_physical(x,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);energies={}
    for s,e in [(0,60)]+[(s,s+10) for s in range(0,60,10)]:
        for g in protocol['VJP_order']:
            if g in gr:
                part=rotations[:,s:e,gr[g]];P=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
            else:
                part=face[:,s:e,fa[g]];P=(part-part.mean(dim=1,keepdim=True)).square().mean()
            energies[f'{g}/{s}:{e}']=P
    intervalbank=json.loads((ROOT/materials['intervals']).read_bytes());intervals={k:(r['lower_energy'],r['upper_energy']) for k,r in intervalbank['intervals'].items()};merits=activity_restoration_merits(energies,intervals)
    receipts={z['group']:z for z in worker['phase_receipts'] if 'violation_merit' in z};qchecks=[]
    independent=json.loads((ROOT/'logs/e303_finite_energy_20261014_r2/analysis_v1.json').read_bytes());independent={r['key']:r['candidate_energy'] for r in independent['rows']}
    for key,P in energies.items():p.require(math.isclose(float(P),independent[key],abs_tol=1e-12,rel_tol=1e-9),'All42 independent SciPy/NumPy actual energies')
    for i,g in enumerate(protocol['VJP_order']):
        budget();q=torch.autograd.grad(merits[g],x,retain_graph=i<5)[0].numpy();saved=raw[g+'_output_cotangent'];error=float(np.abs(q-saved).max());tol=plan['output_abs']+plan['output_rel']*float(np.abs(q).max())
        p.require(error<=tol and np.linalg.norm(saved)>0 and np.isfinite(saved).all(),'Six actual CPU/GPU output merit cotangents')
        p.require(math.isclose(float(merits[g]),receipts[g]['violation_merit'],abs_tol=1e-12,rel_tol=1e-9),'Six exact actual violation merits');qchecks.append(dict(group=g,max_error=error,tolerance=tol,merit=float(merits[g])))
    layout=worker['named_layout'];p.require(len(layout)==552 and sum(z['count'] for z in layout)==156042224,'Original full named parameter layout')
    reviews=[];coordinates=0
    for item in worker['gradient_maps']:
        budget();p.require(p.snapshot(item['binding']['path'])['binding']==item['binding'],'Whole actual parameter map bound');h=hashlib.sha256();norms=[];nonzero=0
        with (ROOT/item['binding']['path']).open('rb') as f:
            for entry in layout:
                budget();v=np.fromfile(f,dtype=np.float64,count=entry['count']);p.require(v.size==entry['count'] and np.isfinite(v).all(),'Every936M saved actual coordinate finite')
                h.update(entry['name'].encode());h.update(str(tuple(entry['shape'])).encode());h.update(memoryview(v).cast('B'));norms.append(float(v@v));nonzero+=int(np.count_nonzero(v));coordinates+=v.size
            p.require(f.read(1)==b'' and h.hexdigest()==item['named_digest'],'Full named digest and exact EOF')
        norm2=math.fsum(norms);p.require(nonzero>0 and norm2>0 and math.isclose(norm2,math.fsum(item['branch_squared_norm'].values()),abs_tol=1e-10,rel_tol=1e-8),'Whole parameter merit map nonzero and branch energy accounted')
        reviews.append(dict(group=item['label'],binding=item['binding'],coordinates=156042224,nonzero_coordinates=nonzero,squared_norm=norm2,connected_parameter_count=item['connected_parameter_count']))
    p.require(coordinates==936253344,'All six actual full parameter maps reviewed');budget()
    report=dict(status='PASS_ALL42_SIX_RESTORATION_PARAMETER_MAPS_DIAGNOSTICS_ONLY',full_maps=reviews,output_cotangent_checks=qchecks,
        actual_merits={g:receipts[g]['violation_merit'] for g in protocol['VJP_order']},independent_physical_energy_checks=42,
        full_coordinates_reviewed=coordinates,complete_parameter_directional_finite_difference_checks=0,source_state_and_objects_restored=True,
        native_worker_exit=exit_fact,native_owned_resources_closed=True,temporary_anchor_hash=final['temporary_anchor_hash'],original_anchor_candidate_status='STOP',
        actual_field_calls=6400,parameter_VJPs=6,optimizer_updates=0,training_admitted=False,quality='NOT_EVALUATED',independent_researcher=False,
        CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak)
    total_budget()
    print(json.dumps(dict(status=report['status'],coordinates=coordinates,binding=p.save('author_review_v1.json',report))))
if __name__=='__main__':main(sys.argv[1])
