# -*- coding: utf-8 -*-
"""Actual saved-output CPU VJPs and fixed two-scale checks of six new merits."""
from pathlib import Path
import importlib.abc,importlib.machinery,importlib.util,json,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e303_finite_energy_r2 as a
OUT=ROOT/'logs/e303_activity_restoration_20261014';SOURCE='assets/audit_e303_activity_restoration_v1.py'
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
def main(mode):
    if mode=='prepare':
        a.require(not OUT.exists(),'New fixed CPU output-merit protocol')
        p=a.read(a.F+'protocol_v1.json');paths=[SOURCE,'assets/finite_activity_restoration_e303_v1.py','assets/analyze_e303_finite_energy_r2.py',
            'logs/e303_finite_energy_20261014_r2/analysis_v1.json',a.F+'protocol_v1.json',a.F+'worker_result_v1.json']
        paths += [r['binding']['path'] for r in p['sources'] if r['binding']['path'].split('/')[0] in ('utils','datasets')]
        paths += [a.read(a.F+'worker_result_v1.json')['raw_binding']['path'],next(r['binding']['path'] for r in p['materials'] if r['role']=='bank')]
        OUT.mkdir();save('CPU_plan_v1.json',dict(inputs=[a.binding(x) for x in dict.fromkeys(paths)],fixed_h=[1e-4,5e-5],
            derivative_abs=1e-7,derivative_rel=1e-4,CPU_seconds=180,CPU_RSS_bytes=2<<30,expected_output_VJPs=6,expected_numeric_checks=12,
            output_direction='Unit Euclidean normalized saved candidate-minus-B1 output; never a parameter perturbation or new model point.',
            rule='Separate sum of squared double-sided energy excess for all seven original supports per anatomical group. No cross-group sum, weights, epsilon, scale search or training loss.',
            actual_model_calls=0,parameter_VJPs=0,optimizer_updates=0));print('PREPARED_SIX_GROUP_ALL42_OUTPUT_MERIT_CHECKS');return
    start=time.monotonic();plan=json.loads((OUT/'CPU_plan_v1.json').read_bytes());a.require(not (OUT/'review_v1.json').exists(),'One CPU output-merit review')
    for b in plan['inputs']:a.require(a.binding(b['path'])==b,'Frozen output-merit inputs')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);a.require(time.monotonic()-start<180 and peak<2<<30 and not torch.cuda.is_initialized(),'CPU bounded, no CUDA')
    protocol=a.read(a.F+'protocol_v1.json');bound={r['binding']['path']:r for r in protocol['sources']};leaves={}
    # Load the bound real conversion source leaves without dataset constructors.
    for package in ('utils','datasets'):
        a.require(package not in sys.modules,'Fresh conversion modules');m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];a.require(a.binding(path)==bound[path]['binding'],'Frozen actual physical conversion');m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            a.require(name in leaves and target is None,'Actual bound leaf only');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.finite_activity_restoration_e303_v1 import activity_restoration_merits,GROUPS
    worker=a.read(a.F+'worker_result_v1.json');bankpath=next(r['binding']['path'] for r in protocol['materials'] if r['role']=='bank')
    with np.load(ROOT/bankpath,allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    baseline=torch.from_numpy(raw['baseline_B1']);candidate=torch.from_numpy(raw['six_full_group_proposed_point']);direction=candidate-baseline;direction=direction/torch.linalg.vector_norm(direction)
    gr,fa=_groups(CANONICAL_SPINE_NECK_141_JOINTS);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    rows=a.read('logs/e303_finite_energy_20261014_r2/analysis_v1.json')['rows'];intervals={}
    for r in rows:
        P,G=r['baseline_energy'],r['target_energy'];B=G**.5;error=abs(P**.5-B)
        intervals[r['key']]=(P if P<G else max(0.,B-error)**2,P if P>G else (B+error)**2)
    def energies(x):
        rot,face=_physical(x,**stats);out={}
        for s,e in [(0,60)]+[(s,s+10) for s in range(0,60,10)]:
            rr=rot[:,s:e];ff=face[:,s:e]
            for g in GROUPS:
                if g in gr:
                    part=rr[:,:,gr[g]];P=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
                else:
                    part=ff[:,:,fa[g]];P=(part-part.mean(dim=1,keepdim=True)).square().mean()
                out[f'{g}/{s}:{e}']=P
        return out
    # Each new function differentiates the real saved physical output, not a mocked callback.
    x=candidate.clone().requires_grad_(True);en=energies(x);merits=activity_restoration_merits(en,intervals);dots={};qnorms={};scalarchecks=[]
    for i,g in enumerate(GROUPS):
        budget();q=torch.autograd.grad(merits[g],x,retain_graph=i<5)[0];dots[g]=float((q*direction).sum());qnorms[g]=float(torch.linalg.vector_norm(q))
        independent=sum(max(0.,r['candidate_energy']-intervals[r['key']][1])**2+max(0.,intervals[r['key']][0]-r['candidate_energy'])**2 for r in rows if r['group']==g)
        error=abs(float(merits[g])-independent);a.require(error<=1e-12+1e-9*abs(independent),'Six NumPy/SciPy merits match actual torch');a.require(float(merits[g])>0 and qnorms[g]>0,'Every currently violating group has a finite nonzero output gradient');scalarchecks.append(dict(group=g,value=float(merits[g]),independent=independent,error=error,q_norm=qnorms[g]))
    checks=[]
    with torch.no_grad():
        for h in plan['fixed_h']:
            budget();plus=activity_restoration_merits(energies(candidate+h*direction),intervals);minus=activity_restoration_merits(energies(candidate-h*direction),intervals)
            for g in GROUPS:
                numeric=float((plus[g]-minus[g])/(2*h));tol=plan['derivative_abs']+plan['derivative_rel']*abs(dots[g]);error=abs(numeric-dots[g]);checks.append(dict(group=g,h=h,derivative=dots[g],numeric=numeric,error=error,tolerance=tol,passed=error<=tol))
    budget();passed=sum(r['passed'] for r in checks)
    save('review_v1.json',dict(status='PASS_ALL42_SIX_MERIT_OUTPUT_DERIVATIVES_ONLY' if passed==12 else 'OUTPUT_MERIT_DERIVATIVE_UNRESOLVED',
        scalar_checks=scalarchecks,derivative_checks=checks,passed_checks=passed,expected_checks=12,output_VJPs=6,parameter_VJPs=0,all42_regions_covered=True,
        actual_model_calls=0,optimizer_updates=0,new_parameter_candidate=False,CUDA_initialized=torch.cuda.is_initialized(),CPU_seconds=time.monotonic()-start,CPU_RSS_peak_bytes=peak,
        future_complete_parameter_VJPs_required=True,finite_quality_accepted=False,training_admitted=False))
    print(json.dumps(dict(passed=passed,total=12,CPU_seconds=time.monotonic()-start,CPU_RSS_peak_bytes=peak)))
if __name__=='__main__':main(sys.argv[1])
