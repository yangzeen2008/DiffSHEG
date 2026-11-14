# -*- coding: utf-8 -*-
"""Repair the extracted kernel dependency; preserve the consumed failed run."""
from pathlib import Path
import ast, json, subprocess, sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

OLD_NS = 'logs/e407_stable_native_reference_20261018'
NEW_NS = OLD_NS + '_r2'
SOURCE = 'assets/prepare_e407_stable_native_reference_r2_v1.py'
KERNEL = 'assets/stable_parameter_dot_e406_r2_v1.py'

PREPARE = '''def prepare():
    c.framework_free()
    c.require(not OUT.exists(), 'Fresh corrected preparation; no complete-run retry')
    previous=read('logs/e407_stable_native_reference_20261018/CPU_plan_v1.json')
    stopped=read('logs/e407_stable_native_reference_20261018/CPU_outcome_v1.json')
    c.require(stopped['status']=='STOP_E407_CPU_REFERENCE_NO_RETRY', 'Preserve original consumed STOP')
    c.require(not (ROOT/'logs/e407_stable_native_reference_20261018/CPU_review_v1.json').exists(), 'Original run did not finish any reference')
    for row in previous['sources']+previous['protected']+list(previous['inputs'].values()):c.verify(row)
    original=ast.parse((ROOT/'assets/stable_parameter_dot_e406_v1.py').read_bytes())
    corrected=ast.parse((ROOT/KERNEL).read_bytes())
    fn=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create_expanded_dot')
    c.require(ast.dump(fn(original),include_attributes=False)==ast.dump(fn(corrected),include_attributes=False), 'Identical numerical kernel, helper dependency only')
    OUT.mkdir()
    result=subprocess.run([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=45)
    c.require(result.returncode==0, 'Isolated actual21-map chunk preflight: '+result.stderr[-2000:])
    receipt=load('CPU_preflight_v1.json')
    c.require(receipt['status']=='PASS_REAL21_MAP_CHUNK_DEPENDENCIES_AND_EXACT_PRODUCTS' and receipt['sample_count']==5120, 'Actual corrected validate path exercised')
    plan=dict(previous)
    plan['status']='PREPARED_E407_R2_REAL_CHUNK_CHECKED_NOT_RUN'
    plan['sources']=[c.snapshot(SOURCE),c.snapshot(KERNEL)]+previous['sources']
    plan['inputs']=dict(previous['inputs'],r2_preflight=c.snapshot(NS+'/CPU_preflight_v1.json'),original_stop=c.snapshot('logs/e407_stable_native_reference_20261018/CPU_outcome_v1.json'))
    plan['preflight_does_not_admit_reference_or_column']=True
    plan['original_failed_namespace_preserved']=True
    binding=save('CPU_plan_v1.json',plan)
    print(json.dumps(dict(status=plan['status'],binding=binding,preflight_seconds=receipt['CPU_seconds'],full_run_started=False)),flush=True)
'''

PREFLIGHT = '''def preflight():
    c.framework_free();began=time.monotonic()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import builtins,importlib,symtable
    import numpy as np,psutil
    module=importlib.import_module('assets.stable_parameter_dot_e406_r2_v1')
    missing=[]
    def check(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in module.__dict__ and not hasattr(builtins,symbol.get_name()):missing.append(symbol.get_name())
        for child in table.get_children():check(child)
    check(symtable.symtable((ROOT/KERNEL).read_text('utf8'),KERNEL,'exec'))
    c.require(not missing,'No unresolved global dependencies in any extracted function: '+str(missing))
    plan=read('logs/e407_stable_native_reference_20261018/CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    manifest=read(plan['inputs']['manifest']['binding']['path']);signed=read(plan['inputs']['signed']['binding']['path'])
    n=min(262144,manifest['named_layout'][0]['count']);norm=signed['positive_raw_normalizer']
    c.require(n==262144 and norm>0,'Same first complete worker chunk and actual normalizer')
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    samples=[];dot=module.create_expanded_dot(np,samples);values=[];chunk_bindings=[]
    for row in plan['parameter_maps']:
        path=ROOT/row['binding']['path'];c.require(c.identity(c.plain(path))==row['identity'],'Original real parameter map identity')
        with path.open('rb',buffering=0) as handle:
            c.require(c.identity(os.fstat(handle.fileno()))==row['identity'],'Original real map handle')
            v=np.fromfile(handle,dtype='<f8',count=n)
        c.require(handle.closed and len(v)==n and np.isfinite(v).all(),'Real complete first chunk, file closed')
        values.append(v);chunk_bindings.append(dict(path=row['binding']['path'],bytes=n*8,sha256=hashlib.sha256(memoryview(v).cast('B')).hexdigest()))
    direction=-values[0]/norm;checks=[]
    for index,h in enumerate(values[1:]):
        with_validation=dot(direction,h,validate=True);without_validation=dot(direction,h,validate=False)
        c.require(with_validation==without_validation,'Validation helper does not alter numerical result')
        c.require(time.monotonic()-began<35 and psutil.Process().memory_info().rss<2<<30,'Bounded35sec/2GiB real chunk check')
        checks.append(dict(raw_index=index,first_chunk_expansion=with_validation[0],first_chunk_allowance=with_validation[1],not_full_reference=True))
    unpack=lambda x:F(int(x['numerator']),int(x['denominator']))
    c.require(len(samples)==5120 and all(unpack(x['exact_product'])==unpack(x['expanded_product']) and unpack(x['difference'])==0 for x in samples),'All5120 real coordinate products exactly agree')
    spec=read(plan['inputs']['spec']['binding']['path'])
    c.require(len(spec['metric_order'])==28 and len(spec['native_chain_factors'])==28 and all(len(row)==20 for row in spec['recovery28_from_current20']),'Native28 recovery dimensions unchanged')
    for chain,row in zip(spec['native_chain_factors'],spec['recovery28_from_current20']):
        for coefficient in row:F(chain)*F(coefficient)
    c.require(not any(name.split('.')[0] in ('torch','models','trainers','datasets','scipy') for name in sys.modules),'No GPU/model/AD/solver import')
    binding=save('CPU_preflight_v1.json',dict(status='PASS_REAL21_MAP_CHUNK_DEPENDENCIES_AND_EXACT_PRODUCTS',source_binding=c.snapshot(SOURCE)['binding'],kernel_binding=c.snapshot(KERNEL)['binding'],unresolved_global_dependencies=missing,CPU_seconds=time.monotonic()-began,CPU_RSS_bytes=psutil.Process().memory_info().rss,full_run_started=False,parameter_files=21,chunk_coordinates=n,bytes_read=21*n*8,chunk_bindings=chunk_bindings,checks=checks,sample_count=len(samples),all5120_exact=True,validate_on_off_identical=True,all_handles_closed=True,full_file_SHA_not_checked=True,full28_reference_not_generated=True,new_GPU_calls=0,new_AD_calls=0,new_column_admitted=False))
    print(json.dumps(dict(binding=binding,full_run_started=False)),flush=True)
'''


def main():
    c.framework_free()
    c.require(not (ROOT/SOURCE).exists() and not (ROOT/KERNEL).exists(), 'Fresh repair artifacts')
    kernel=(ROOT/'assets/stable_parameter_dot_e406_v1.py').read_text('utf8')
    tree=ast.parse((ROOT/'assets/audit_e406_two_jerk_precision_v1.py').read_bytes())
    helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='pack')
    # Copy the missing original helper exactly; preserve all arithmetic bodies.
    kernel=kernel.replace('def create_expanded_dot',ast.unparse(helper)+'\n\ndef create_expanded_dot',1)
    with (ROOT/KERNEL).open('x',encoding='utf8',newline='\n') as f:f.write(kernel)
    source=(ROOT/'assets/prepare_e407_stable_native_reference_v1.py').read_text('utf8')
    start=source.index('def prepare():');end=source.index('\ndef worker():',start)
    source=source[:start]+PREPARE+'\n'+PREFLIGHT+'\n'+source[end:]
    source=source.replace("SOURCE='assets/prepare_e407_stable_native_reference_v1.py';KERNEL='assets/stable_parameter_dot_e406_v1.py'",f"SOURCE='{SOURCE}';KERNEL='{KERNEL}'")
    source=source.replace("NS='logs/e407_stable_native_reference_20261018';",f"NS='{NEW_NS}';")
    source=source.replace('from assets.stable_parameter_dot_e406_v1 import create_expanded_dot','from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot')
    source=source.replace("    elif sys.argv[1:]==['--run']:","    elif sys.argv[1:]==['--preflight']:preflight()\n    elif sys.argv[1:]==['--run']:")
    source=source.replace('# opened above. Targets are parameter-data-derived, not fitted to JVP values.','# decoded above (their frozen file bytes were hashed). Targets do not depend on JVP values.')
    # Keep real sample evidence on full execution as well as the preflight.
    source=source.replace("raw=[math.fsum(v) for v in parts];", "sample_binding=save('real_coordinate_product_checks_v1.json',dict(sample_count=len(samples),checks=samples,no_synthetic_inputs=True))\n    raw=[math.fsum(v) for v in parts];")
    source=source.replace("stable_reference_binding=reference,comparison_rows=comparisons", "stable_reference_binding=reference,sample_validation_binding=sample_binding,fully_verified_parameter_map_bindings=[row['binding'] for row in rows],comparison_rows=comparisons")
    ast.parse(source)
    with (ROOT/SOURCE).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/SOURCE),'--prepare'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=55)
    print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr)
    c.require(result.returncode==0,'Corrected real-chunk preparation complete, no full execution')


if __name__=='__main__':main()
