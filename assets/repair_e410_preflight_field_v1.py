# -*- coding: utf-8 -*-
"""Correct a certificate result field before any LP has run; retain failed prep."""
from pathlib import Path
import ast,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

def main():
    c.framework_free();old='logs/e410_retained_screen21_20261018'
    c.require(not (ROOT/old/'CPU_consumed_v1.json').exists() and not (ROOT/old/'LP_1_started_v1.json').exists(),'No runtime or LP was started by incomplete preflight')
    cert='assets/certificate_exact_e410_r2_v1.py';source='assets/assess_e410_screen21_r2_v1.py'
    for path in (cert,source):c.require(not (ROOT/path).exists(),'Fresh corrected preparation')
    original=(ROOT/'assets/certificate_exact_e410_v1.py').read_text('utf8')
    c.require(original.count('all20_weighted_normals_exactly_zero')==1,'Only stale keyword argument label')
    corrected=original.replace('all20_weighted_normals_exactly_zero','all21_weighted_normals_exactly_zero')
    class FieldOnly(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg=='all20_weighted_normals_exactly_zero':node.arg='all21_weighted_normals_exactly_zero'
            return self.generic_visit(node)
    c.require(ast.dump(FieldOnly().visit(ast.parse(original)),include_attributes=False)==ast.dump(ast.parse(corrected),include_attributes=False),'All numerical algorithms unchanged; keyword label only')
    with (ROOT/cert).open('x',encoding='utf8',newline='\n') as f:f.write(corrected)
    executor=(ROOT/'assets/assess_e410_screen21_v1.py').read_text('utf8')
    executor=executor.replace('assets/assess_e410_screen21_v1.py',source).replace('certificate_exact_e410_v1','certificate_exact_e410_r2_v1').replace("NS='logs/e410_retained_screen21_20261018'","NS='logs/e410_retained_screen21_20261018_r2'")
    executor=executor.replace("independent_model=prior['independent_review_binding']['path'])","independent_model=prior['independent_review_binding']['path'],preparation_failure='logs/e410_retained_screen21_20261018/preflight_process_v1.json')")
    executor=executor.replace("'assets/build_e410_screen21_v1.py','assets/worker_platform_cache_e390_v1.py'","'assets/build_e410_screen21_v1.py','assets/repair_e410_preflight_field_v1.py','assets/worker_platform_cache_e390_v1.py'")
    ast.parse(executor)
    with (ROOT/source).open('x',encoding='utf8',newline='\n') as f:f.write(executor)
    result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/source),'--prepare'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=55)
    print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr);c.require(result.returncode==0,'Real21-column preflight completed before any LP')

if __name__=='__main__':main()
