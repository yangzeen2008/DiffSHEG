# -*- coding: utf-8 -*-
"""Adapt the existing bounded screen to the admitted21-column matrix."""
from pathlib import Path
import ast,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e410_screen21_v1.py'
CERT='assets/certificate_exact_e410_v1.py'
EXACT='assets/retained_screen_exact_e410_v1.py'

PREPARE = '''def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh accepted21-variable screen')
    prior=read(PRE+'execution_summary_20261018_v1.json');binding=prior['next_CPU_scope_binding']
    c.require(c.snapshot(binding['path'])['binding']==binding and prior['feasibility_status']=='NOT_ASSESSED','Accepted prepared21 screen, not a repeated solve')
    req=read(binding['path']);old=read(PRE+'CPU_plan_v1.json');old_solver=read(req['original_solver_plan_binding']['path'])
    c.require(req['coefficient_count']==21 and req['retained_sides']==9086 and req['maximum_LP_calls']==2 and req['per_LP_seconds']==25 and req['worker_seconds']==90,'Exactly accepted21-variable screen scope')
    for key in ('model_binding','arrays_binding','subset_binding','original_solver_plan_binding'):
        value=req[key];c.require(c.snapshot(value['path'])['binding']==value,'Accepted original input SHA')
    c.require(req['solver_method']==old_solver['solver_method'] and req['solver_options']==old_solver['solver_options'],'Inherited frozen solver options, no retuning')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',requirements=binding['path'],model=req['model_binding']['path'],arrays=req['arrays_binding']['path'],subset=req['subset_binding']['path'],old_certificate=old['inputs']['old_certificate']['binding']['path'],old_projection=old['inputs']['new_projection']['binding']['path'],independent_model=prior['independent_review_binding']['path'])
    for key,row in old_solver['inputs'].items():
        if key.startswith('solver_'):c.verify(row);paths[key]=row['binding']['path']
    sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,EXACT,'assets/certificate_exact_e410_v1.py','assets/build_e410_screen21_v1.py','assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,EXACT,'assets/certificate_exact_e410_v1.py'):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    save('CPU_plan_v1.json',dict(status='FROZEN_E410_SAME9086_SCREEN21_COEFFICIENTS',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,coefficient_count=21,maximum_LP_calls=2,per_LP_seconds=25,maximum_certificate_support=22,automatic_retries=0,direct_human_reply='按方案继续推进主线',solver_method=req['solver_method'],solver_options=req['solver_options'],primary=req['scope'],new_GPU_calls=0,new_model_calls=0,new_network_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,scientific_tolerance=0,no_automatic_followup_solve_point_GPU_or_training=True))
    result=subprocess.run([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=45)
    save('preflight_process_v1.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require(result.returncode==0,'Actual21-column preflight: '+result.stderr[-2000:])
    ready=save('launch_ready_v1.json',dict(status='PASS_REAL21_COLUMN_NEGATIVE_CONTROL_NO_LP_RUN',plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E410_SAME_SCREEN21_VARIABLES',binding=ready)),flush=True)
'''

PREFLIGHT = '''def preflight():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import builtins,importlib,symtable
    import numpy as np
    certificate_module=importlib.import_module('assets.certificate_exact_e410_v1')
    screen_module=importlib.import_module('assets.retained_screen_exact_e410_v1')
    missing=[]
    for module in (certificate_module,screen_module):
        def visit(table):
            for symbol in table.get_symbols():
                if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in module.__dict__ and not hasattr(builtins,symbol.get_name()):missing.append(symbol.get_name())
            for child in table.get_children():visit(child)
        visit(symtable.symtable(Path(module.__file__).read_text('utf8'),module.__file__,'exec'))
    c.require(not missing,'No missing extracted helper dependencies: '+str(missing))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    model=get('model');subset=get('subset');kept=subset['retained_side_indices'];old=get('old_certificate');projection=get('old_projection')
    with np.load(ROOT/plan['inputs']['arrays']['binding']['path'],allow_pickle=False) as z:C=z['conjunctive_matrix'][kept].copy();A=z['primitive_response'].copy()
    c.require(C.shape==(9086,21) and A.shape==(5985,21) and len(model['direction_order'])==21,'Actual21-dimensional complete arrays')
    rhs=[model['conjunctive_rhs_exact'][side] for side in kept];positions={side:i for i,side in enumerate(kept)}
    old_real=dict(support=[positions[side] for side in old['original_side_indices']],multipliers=old['multipliers'])
    def budget():c.require(time.monotonic()-began<35,'Bounded real preflight35sec')
    failed=certificate_module.verify_certificate(C,rhs,old_real,budget)
    c.require(failed['status']=='EXACT_CERTIFICATE_NOT_VALID' and not failed['all21_weighted_normals_exactly_zero'] and failed['normalization_exact'] and failed['nonnegative'],'Old actual certificate must fail because of the real21st column')
    # Add one real retained matrix row with zero weight only as a dimensional
    # boundary check. It is not reconstructed, solved, or proposed as evidence.
    extra=next(i for i in range(len(rhs)) if i not in old_real['support'])
    padded=dict(support=old_real['support']+[extra],multipliers=old_real['multipliers']+[certificate_module.pack(certificate_module.F(0))])
    failed22=certificate_module.verify_certificate(C,rhs,padded,budget)
    c.require(len(padded['support'])==22 and failed22==failed,'22-support verification preserves the genuine negative control; no new certificate')
    entry=sum((certificate_module.unpack(y)*certificate_module.F(float(C[i,20])) for i,y in zip(old_real['support'],old_real['multipliers'])),certificate_module.F(0))
    c.require(entry==certificate_module.unpack(projection['exact_certificate_new_entry'])!=0,'Actual final column explicitly contributes, never ignored')
    c.require(not any(name.split('.')[0] in ('scipy','torch','models','trainers','datasets') for name in sys.modules),'Preflight did not import a solver or model')
    binding=save('CPU_preflight_v1.json',dict(status='PASS_ACTUAL21_COLUMN_CERTIFICATE_NEGATIVE_CONTROL_AND22_SUPPORT_BOUNDARY',actual_retained_shape=list(C.shape),actual_primitive_shape=list(A.shape),old_certificate_result=failed,zero_padded22_support_control_result=failed22,actual_new_column_projection_float=float(entry),unresolved_globals=missing,CPU_seconds=time.monotonic()-began,LP_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    print(json.dumps(dict(binding=binding,LP_calls=0)),flush=True)
'''

def main():
    c.framework_free()
    for path in (SOURCE,CERT,EXACT):c.require(not (ROOT/path).exists(),'Fresh21-variable executor source')
    # Change only the original numerical dimension constants, simultaneously.
    class Dimensions(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (20,21):return ast.copy_location(ast.Constant(value={20:21,21:22}[node.value]),node)
            if isinstance(node.value,str):return ast.copy_location(ast.Constant(value=node.value.replace('all20_weighted_normals_exactly_zero','all21_weighted_normals_exactly_zero')),node)
            return node
    tree=ast.parse((ROOT/'assets/feasibility_exact_e395_v1.py').read_bytes())
    selected=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)) or isinstance(node,ast.FunctionDef) and node.name in ('pack','unpack','reconstruct','verify_certificate')]
    cert_tree=Dimensions().visit(ast.Module(body=selected,type_ignores=[]))
    for node in cert_tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('reconstruct','verify_certificate'):
            node.body.insert(1 if isinstance(node.body[0],ast.Expr) else 0,ast.parse("if C.shape[1] != 21 or C.shape[0] != len(rhs): raise ValueError('Expected actual21-column matrix and complete RHS')").body[0])
    cert_source='"""Original exact rational certificate algorithm adapted to21 variables/22 equations."""\n'+ast.unparse(ast.fix_missing_locations(cert_tree))+'\n'
    with (ROOT/CERT).open('x',encoding='utf8',newline='\n') as f:f.write(cert_source)
    screen_tree=ast.parse((ROOT/'assets/relaxed_screen_exact_e397_v1.py').read_bytes());screen_tree=Dimensions().visit(screen_tree)
    check=next(node for node in screen_tree.body if isinstance(node,ast.FunctionDef) and node.name=='verify_returned_screen')
    check.body.insert(0,ast.parse("if A.shape != (5985,21) or len(x) != 21 or len(model['direction_order']) != 21: raise ValueError('All21 returned coefficients required')").body[0])
    with (ROOT/EXACT).open('x',encoding='utf8',newline='\n') as f:f.write(ast.unparse(ast.fix_missing_locations(screen_tree))+'\n')
    original=(ROOT/'assets/assess_e397_relaxed_screen_v1.py').read_text('utf8')
    start=original.index('def prepare():');end=original.index('\ndef worker():',start)
    source=original[:start]+PREPARE+'\n'+PREFLIGHT+'\n'+original[end:]
    tree=ast.parse(source);worker=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='worker')
    worker=Dimensions().visit(worker);lines=source.splitlines(keepends=True)
    source=''.join(lines[:worker.lineno-1])+ast.unparse(ast.fix_missing_locations(worker))+'\n'+''.join(lines[worker.end_lineno:])
    source=source.replace("SOURCE='assets/assess_e397_relaxed_screen_v1.py';EXACT='assets/relaxed_screen_exact_e397_v1.py'",f"SOURCE='{SOURCE}';EXACT='{EXACT}'")
    source=source.replace("NS='logs/e397_relaxed_affine_screen_20261018'","NS='logs/e410_retained_screen21_20261018'")
    source=source.replace("PRE='logs/e396_nonnegative_energy_structure_20261018/'","PRE='logs/e409_complete_affine21_20261018/'")
    source=source.replace('from assets.feasibility_exact_e395_v1 import reconstruct','from assets.certificate_exact_e410_v1 import reconstruct').replace('from assets.relaxed_screen_exact_e397_v1 import verify_returned_screen','from assets.retained_screen_exact_e410_v1 import verify_returned_screen')
    source=source.replace('E397','E410')
    # Preparation publishes real preflight metadata; preserve it instead of
    # generating another record in the consumed runtime namespace.
    source=source.replace("        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()","        budget()")
    source=source.replace("    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted bounded screen, no retry')", "    c.framework_free();plan=load('CPU_plan_v1.json');ready=load('launch_ready_v1.json');c.require(c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'] and c.snapshot(ready['preflight_binding']['path'])['binding']==ready['preflight_binding'],'Frozen actual21 preflight');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted bounded screen, no retry')")
    source=source.replace("    elif sys.argv[1:]==['--run']:","    elif sys.argv[1:]==['--preflight']:preflight()\n    elif sys.argv[1:]==['--run']:")
    ast.parse(source)
    with (ROOT/SOURCE).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/SOURCE),'--prepare'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=55)
    print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr);c.require(result.returncode==0,'Actual21 matrix preflight before any solver call')

if __name__=='__main__':main()
