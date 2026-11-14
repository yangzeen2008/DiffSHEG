# -*- coding: utf-8 -*-
"""Prepare22-primitive output cotangent/21 genuine capture validation."""
from pathlib import Path
import ast,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e412_output22_v1.py'
GEOMETRY='assets/composite_output_geometry_e412_v1.py'

PREPARE='''def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one22-term output-gradient review')
    prior=read(PRE+'execution_summary_20261018_v1.json');rb=prior['next_CPU_scope_binding'];c.require(c.snapshot(rb['path'])['binding']==rb,'Accepted CPU output22 scope')
    req=read(rb['path']);old=read(PRE+'CPU_plan_v1.json');paths=dict(prior=PRE+'execution_summary_20261018_v1.json',scope=rb['path'])
    for role,key in [('packet','composite_packet_binding'),('bank','bank_binding'),('contract','original_contract_binding'),('original_protocol','original_reference_scope_binding'),('information','independent_information_binding'),('old_seed','old_composite_output_seed_binding'),('registry','existing21_registry_binding')]:
        binding=req[key];c.require(c.snapshot(binding['path'])['binding']==binding,'Original accepted physical input');paths[role]=binding['path']
    c.require(len(req['original21_capture_bindings'])==21 and req['maximum_CPU_output_gradient_evaluations']==1 and req['worker_seconds']==90,'21 real captures and one90sec output-AD task')
    for item in req['original21_capture_bindings']:
        binding=item['binding'];c.require(c.snapshot(binding['path'])['binding']==binding,'Saved genuine capture SHA');paths['capture%02d'%item['index']]=binding['path']
    binding=read(paths['packet'])['original_model_binding'];c.require(c.snapshot(binding['path'])['binding']==binding,'Original21 primitive model');paths['model']=binding['path']
    protocol=read(paths['original_protocol']);physical=('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py')
    sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,GEOMETRY,'assets/prepare_e412_output22_v1.py','assets/composite_output_geometry_e400_v1.py','assets/worker_platform_cache_e390_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/probe_e376_saved_anchor_fixed_point_v1.py']+list(c.HELPERS))]
    for path in physical:
        row=next(row for row in protocol['sources'] if row['binding']['path']==path);c.verify(row);sources.append(row)
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,GEOMETRY):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    numeric=req['inherited_numeric_limits'];old_numeric=read('logs/e400_composite_output_cotangent_20261018/CPU_plan_v1.json')
    c.require(all(old_numeric[key]==value for key,value in numeric.items()),'Original E400 numeric limits unchanged')
    save('CPU_plan_v1.json',dict(status='FROZEN_E412_SINGLE22_TERM_OUTPUT_GRADIENT_21_REAL_PAIRINGS',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_CPU_autograd_calls=1,independent_analytic_primitive_formulas=22,actual_LP_calls=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,scientific_tolerance=0,automatic_retries=0,training_authorized=False,sealed_holdout_authorized=False,scope=req['scope'],**numeric))
    result=subprocess.run([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=45)
    save('preflight_process_v1.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require(result.returncode==0,'Actual22 primitive/21 capture no-AD preflight: '+result.stderr[-2000:])
    ready=save('launch_ready_v1.json',dict(status='PASS_E412_REAL22_SCALARS_462_ANALYTIC_PAIRS_NO_AUTOGRAD_YET',plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E412_ONE_CPU_OUTPUT_AD',binding=ready)),flush=True)
'''

PREFLIGHT='''def preflight():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1)
    def budget():
        c.require(time.monotonic()-began<35 and psutil.Process().memory_info().rss<2<<30,'CPU preflight35sec/2GiB')
        c.require(not torch.cuda.is_initialized() and not any(name.split('.')[0] in ('models','trainers') for name in sys.modules),'No CUDA or network/model import')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.composite_output_geometry_e412_v1 import torch_scalar,analytic_adjoint
    packet=get('packet');model=get('model');native={row['metric']:row for row in get('contract')['native_guard_rows']}
    c.require(len(packet['primitive_terms'])==22 and len(packet['actual_rounded_coefficient_projected_expectation_exact'])==21,'Actual22 terms/21 expectations')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={key:z[key].copy() for key in z.files}
    captures=[];first=None;count=0
    for j in range(21):
        with np.load(ROOT/plan['inputs']['capture%02d'%j]['binding']['path'],allow_pickle=False) as z:
            primal={key:z[key].copy() for key in z.files if key.startswith('primal_')};v=z['tangent_committed'].copy()
        if first is None:first=primal
        c.require(len(primal)==13 and set(primal)==set(first) and v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'All actual capture dimensions and original types')
        for key,value in first.items():c.require(primal[key].dtype==value.dtype and primal[key].shape==value.shape and primal[key].tobytes()==value.tobytes(),'All273 saved primal arrays bit-identical');count+=1
        captures.append(v)
    y=first['primal_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    # Real scalar path in no_grad only. No differentiation call in preflight.
    with torch.no_grad():scalar,values=torch_scalar(torch,torch.from_numpy(y),torch.from_numpy(truth),bank,packet,native,budget)
    c.require(not scalar.requires_grad and not values.requires_grad,'Preflight evaluated no differentiable graph')
    independent=analytic_adjoint(np,Rotation,y,truth,bank,packet,native,budget,c.require);c.require(independent['primitive_cotangents'].shape==(22,1,60,192),'All22 genuine analytic output adjoints')
    checks=[]
    for i,term in enumerate(packet['primitive_terms']):
        expected=model['primitive_rows'][term['primitive_index']]['base'];limit=plan['value_abs']+plan['value_rel']*abs(expected)
        c.require(max(abs(float(values[i])-expected),abs(float(independent['primitive_values'][i])-expected))<=limit,'All22 original scalar values, including true gesture velocity')
        for j,v in enumerate(captures):
            got=float(independent['primitive_cotangents'][i].reshape(-1)@v.reshape(-1));want=term['original21_primitive_response'][j];tol=plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want)
            c.require(abs(got-want)<=tol,'Real analytic scalar transpose matches all462 existing observed responses')
            checks.append(dict(term_index=i,direction_index=j,absolute_error=abs(got-want),numeric_limit=tol))
    budget();binding=save('CPU_preflight_v1.json',dict(status='PASS_E412_REAL22_SCALARS_462_PAIRS_WITHOUT_OUTPUT_AD',CPU_seconds=time.monotonic()-began,CPU_RSS_bytes=psutil.Process().memory_info().rss,original_primal_arrays=273,primitive_values_checked=22,analytic_pairs_checked=462,pairs=checks,output_autograd_calls=0,new_network_VJPs=0,new_GPU_calls=0,original_limits_unchanged=True))
    print(json.dumps(dict(binding=binding,output_autograd_calls=0)),flush=True)
'''

TORCH_VELOCITY='''            elif row['component']=='gesture_velocity':
                # Same physical temporal definition as rollout_objectives:
                # body-angular log divided by dt, then squared velocity error.
                dt=1/15
                velocity=_rotation_log(R[:-1].transpose(-1,-2)@R[1:])/dt
                with torch.no_grad():target_velocity=_rotation_log(Rt[:-1].transpose(-1,-2)@Rt[1:])/dt
                endpoints=[frame-1 for frame in frames]
                error=velocity[endpoints][:,ids]-target_velocity[endpoints][:,ids]
                value=error.square().sum(-1).mean()
'''

ANALYTIC_VELOCITY='''            elif row['component']=='gesture_velocity':
                dt=1/15;right=np.asarray(frames);left=right-1;joints=np.asarray(ids)
                S=np.swapaxes(R[left][:,ids],-1,-2)@R[right][:,ids]
                target_S=np.swapaxes(Rt[left][:,ids],-1,-2)@Rt[right][:,ids]
                w=log(S);target_w=log(target_S);error=w/dt-target_w/dt
                value=float(np.square(error).sum(-1).mean())
                eta=transpose_log(w,2*error/(den*dt))
                body[right[:,None],joints[None,:]]+=eta
                body[left[:,None],joints[None,:]]-=(S@eta[...,None])[...,0]
'''

def main():
    c.framework_free()
    for path in (SOURCE,GEOMETRY):c.require(not (ROOT/path).exists(),'Fresh output22 source')
    geometry=(ROOT/'assets/composite_output_geometry_e400_v1.py').read_text('utf8')
    torch_marker="            else:\n                if row['component']!='face_reconstruction':"
    analytic_marker="            else:\n                need(row['component']=='face_reconstruction'"
    c.require(geometry.count(torch_marker)==geometry.count(analytic_marker)==1,'Unique true scalar and analytic MSE branches')
    geometry=geometry.replace(torch_marker,TORCH_VELOCITY+torch_marker,1).replace(analytic_marker,ANALYTIC_VELOCITY+analytic_marker,1)
    ast.parse(geometry)
    with (ROOT/GEOMETRY).open('x',encoding='utf8',newline='\n') as f:f.write(geometry)
    original=(ROOT/'assets/build_e400_composite_output_v1.py').read_text('utf8');start=original.index('def prepare():');end=original.index('\ndef worker():',start)
    source=original[:start]+PREPARE+'\n'+PREFLIGHT+'\n'+original[end:]
    tree=ast.parse(source);worker=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='worker')
    class Dimensions(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (20,21,260,420):return ast.copy_location(ast.Constant(value={20:21,21:22,260:273,420:462}[node.value]),node)
            return node
    worker=Dimensions().visit(worker);lines=source.splitlines(keepends=True)
    source=''.join(lines[:worker.lineno-1])+ast.unparse(ast.fix_missing_locations(worker))+'\n'+''.join(lines[worker.end_lineno:])
    source=source.replace("SOURCE='assets/build_e400_composite_output_v1.py';GEOMETRY='assets/composite_output_geometry_e400_v1.py'",f"SOURCE='{SOURCE}';GEOMETRY='{GEOMETRY}'")
    source=source.replace("NS='logs/e400_composite_output_cotangent_20261018'","NS='logs/e412_certificate22_output_cotangent_20261018'").replace("PRE='logs/e399_certificate_information_20261018/'","PRE='logs/e411_certificate22_information_20261018/'")
    source=source.replace('from assets.composite_output_geometry_e400_v1 import','from assets.composite_output_geometry_e412_v1 import')
    # Simultaneous field conversion: old21 terms become22, old20 captures21.
    fields={'original21_primitive_value_checks':'original22_primitive_value_checks','independent420_primitive_direction_checks':'independent462_primitive_direction_checks','original20_real_JVP_pairings':'original21_real_JVP_pairings','original20_primitive_response':'original21_primitive_response','all_coordinates_primitives_and20_real_JVP_review_v1.json':'all_coordinates_primitives_and21_real_JVP_review_v1.json'}
    source=re.sub('|'.join(map(re.escape,fields)),lambda match:fields[match.group(0)],source)
    source=source.replace('E400_NONCE','E412_NONCE').replace('PASS_E400_','PASS_E412_').replace('E400_CPU_STOP','E412_CPU_STOP')
    source=source.replace("        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()","        budget()")
    source=source.replace("    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One output-gradient CPU execution, no retry')","    c.framework_free();plan=load('CPU_plan_v1.json');ready=load('launch_ready_v1.json');c.require(c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'] and c.snapshot(ready['preflight_binding']['path'])['binding']==ready['preflight_binding'],'Frozen real22/21 no-AD preflight');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One output-gradient CPU execution, no retry')")
    source=source.replace("    elif sys.argv[1:]==['--run']:","    elif sys.argv[1:]==['--preflight']:preflight()\n    elif sys.argv[1:]==['--run']:")
    ast.parse(source)
    with (ROOT/SOURCE).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/SOURCE),'--prepare'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=55)
    print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr);c.require(result.returncode==0,'Real22 primitive/21 capture preflight completed before one output AD')

if __name__=='__main__':main()
