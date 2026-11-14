"""Derive the fixed direction1 adapter and strict pipeline from actual E534."""
from pathlib import Path
import ast, re
ROOT=Path(__file__).resolve().parents[1]
ADAPTER='assets/common_anchor_direction01_e537_v1.py'
RUNTIME='assets/strict_common_anchor_runtime_e537_v1.py'
TARGET='assets/execute_e538_strict_common_anchor_direction01_v1.py'
SUPPORT='assets/direction01_CPU_support_e537_v1.py'


def build(design_binding):
    adapter=(ROOT/'assets/common_anchor_direction00_e529_v1.py').read_text('utf8')
    adapter=re.sub(r'^DESIGN_BINDING = .*$', 'DESIGN_BINDING = '+repr(design_binding),adapter,flags=re.M)
    adapter=adapter.replace('direction00','direction01').replace("value['existing_direction_index'] == 0","value['existing_direction_index'] == 1")
    adapter=adapter.replace("catalog['directions'][0]","catalog['directions'][1]")
    adapter=adapter.replace('existing_direction_index=0','existing_direction_index=1')
    adapter=adapter.replace("direction_receipt['existing_direction_index'] == 0","direction_receipt['existing_direction_index'] == 1")
    runtime=(ROOT/'assets/strict_common_anchor_runtime_e533_v1.py').read_text('utf8')
    runtime=runtime.replace('e534_strict_common_anchor_direction00','e538_strict_common_anchor_direction01').replace('E534_','E538_')
    runtime=runtime.replace('logs/e533_strict_GPU_read_boundary_20261020','logs/e537_direction01_pipeline_preparation_20261020')
    runtime=runtime.replace('direction00','direction01').replace('DIRECTION00','DIRECTION01').replace('normalized_direction0_digest','normalized_direction1_digest')
    runtime=runtime.replace("direction['existing_direction_index']==0","direction['existing_direction_index']==1")
    runtime=runtime.replace("joint_feasibility='UNKNOWN_ONE_COLUMN_ONLY'","joint_feasibility='UNKNOWN_SECOND_COLUMN_NOT_YET_COMBINED'")
    before="        actual=evaluate_case(case,native,values);caps={r['metric']:r['cap'] for r in case['native173']}"
    after=before+"\n        for local in case['local_caps']:\n            c.require(F(native[local['metric']])<=F(local['local_prediction_upper']), 'Every retained stricter Scott local cap')"
    assert runtime.count(before)==1;runtime=runtime.replace(before,after,1)
    worker=(ROOT/'assets/execute_e534_strict_common_anchor_direction00_v1.py').read_text('utf8')
    worker=worker.replace('assets.strict_common_anchor_runtime_e533_v1','assets.strict_common_anchor_runtime_e537_v1')
    worker=worker.replace('assets.common_anchor_direction00_e529_v1','assets.common_anchor_direction01_e537_v1')
    worker=worker.replace('direction00','direction01').replace('DIRECTION00','DIRECTION01').replace('direction0 JVP','direction1 JVP')
    before="    b=save('case173_and5985_directional_response_v1.json',result)"
    after="    result['status']='COMPLETE_ONE_CASE_SAME_POINT_DIRECTION01_RESPONSE'\n"+before
    assert worker.count(before)==1;worker=worker.replace(before,after,1)
    for name,source in zip((ADAPTER,RUNTIME,TARGET),(adapter,runtime,worker)):compile(source,name,'exec')
    return adapter,runtime,worker


def function_source(path,name):
    source=(ROOT/path).read_text('utf8');tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return '\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])+'\n'


def build_support():
    old='assets/prepare_e533_strict_read_boundary_v1.py'
    header='''from pathlib import Path
import ast,copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e537_v1 as runtime
from assets.finalize_e431_screen23_v1 import closed
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS
SOURCE='assets/direction01_CPU_support_e537_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
'''
    replay=function_source('assets/prepare_e530_common_anchor_pipeline_v1.py','worker')
    replay=replay.replace('E530_NONCE','E537_NONCE').replace('CPU_consumed_v1.json','REPLAY_CPU_consumed_v1.json')
    replay=replay.replace("catalog['directions'][0]","catalog['directions'][1]").replace('[i,0]','[i,1]')
    replay=replay.replace('direction00','direction01').replace('DIRECTION00','DIRECTION01').replace('original direction0','original direction1')
    before="    budget();save('CPU_actual_historical_direction01_replay_v1.json'"
    negative="""    from assets import common_anchor_direction01_e537_v1 as adapter
    tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
    rejection=[]
    for spec in adapter.design(ROOT,c.require)['case_specs']:
        reference=adapter.load_reference(root=ROOT,np=np,require=c.require,case_id=spec['case_id'])
        error=None
        try:adapter.validate_capture(np=np,primal=primal,tangent=tangent,archived=reference,require=c.require)
        except (RuntimeError,ValueError,AssertionError) as exc:error=str(exc)
        c.require(error is not None,'Historical direction1 must not pass either current E521 primal reference')
        rejection.append(dict(case_id=spec['case_id'],rejected=True,message=error))
    save('CPU_historical_direction01_current_reference_rejections_v1.json',dict(cases=rejection,new_network_AD_calls=0))
"""
    assert replay.count(before)==1;replay=replay.replace(before,negative+before,1)
    boundary=function_source(old,'worker').replace('def worker():','def boundary_worker():')
    boundary=boundary.replace('E533_NONCE','E537_NONCE').replace('CPU_consumed_v1.json','BOUNDARY_CPU_consumed_v1.json')
    boundary=boundary.replace("CPU_actual_read_boundary_review_v1.json","CPU_actual_read_boundary_review_v1.json")
    owned=function_source(old,'owned').replace('def owned(plan_binding):','def owned(plan_binding,mode):\n    prefix="REPLAY_CPU" if mode=="--cpu-worker" else "BOUNDARY_CPU"')
    owned=owned.replace("save('CPU_consumed_v1.json',","save(prefix+'_consumed_v1.json',")
    owned=owned.replace("(OUT/'CPU_stdout.txt')","(OUT/(prefix+'_stdout.txt'))").replace("(OUT/'CPU_stderr.txt')","(OUT/(prefix+'_stderr.txt'))")
    owned=owned.replace("str(ROOT/SOURCE),'--cpu-worker'","str(ROOT/SOURCE),mode")
    owned=owned.replace("save('CPU_owned_outcome_v1.json',","save(prefix+'_owned_outcome_v1.json',").replace('E533_NONCE','E537_NONCE')
    guards='\n'.join(function_source(old,n) for n in ('guard_worker','test_guard'))
    guards=guards.replace('E533_NONCE','E537_NONCE').replace('assets/strict_common_anchor_runtime_e533_v1.py','assets/strict_common_anchor_runtime_e537_v1.py')
    footer="\nif __name__=='__main__':\n    if sys.argv[1:]==['--cpu-worker']:worker()\n    elif sys.argv[1:]==['--boundary-worker']:boundary_worker()\n    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])\n    else:raise SystemExit('Explicit CPU worker only')\n"
    value=header+'\n'+replay+'\n'+boundary+'\n'+owned+'\n'+guards+footer
    compile(value,SUPPORT,'exec');return value
