# -*- coding: utf-8 -*-
"""Read-only saved-array failure localization. Never retry or admit a column."""
from pathlib import Path
from decimal import Decimal,localcontext
import math,json,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
SOURCE='assets/diagnose_e405_native_adjoint_stop_v1.py'

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');co=p.load('coordinator_result_v1.json')
    p.require(co['status']=='E404_DIRECTION_PIPELINE_STOP_NO_RETRY' and co['CPU_returncode']==1 and co['GPU_parent_returncode']==0,'Original actual case stopped at CPU, never retry it')
    qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();d=co['original_deadline_descriptor']
    def budget():p.require(time.monotonic()-began<60 and qpc.require_domain(d,clock.sample())<d['owner_deadline_tick'],'Read-only failure localization within original600sec, no new execution authority')
    budget();materials={r['role']:r for r in protocol['materials']};spec=p.read(materials['normal_spec']['binding']['path']);worker=p.load('worker_result_v1.json')
    for b in (worker['raw_binding'],materials['normals']['binding']):p.require(p.snapshot(b['path'],budget)['binding']==b,'Original actual arrays and normal bank SHA')
    capture=arrays(worker['raw_binding']['path']);bank=arrays(materials['normals']['binding']['path']);v=capture['tangent_committed'][1];normal_values=bank['normals'][1];n=len(v)
    raw=[normal_values[i*n:(i+1)*n] for i in spec['permutation_archive_rows_to_current20']];rows=[]
    for i,metric in enumerate(spec['metric_order']):
        budget();factor=spec['native_chain_factors'][i];coeff=[factor*x for x in spec['recovery28_from_current20'][i]];support=[(a,r) for a,r in zip(coeff,raw) if a]
        normal=[math.fsum(a*r[k] for a,r in support) for k in range(n)];observed=math.fsum(a*b for a,b in zip(normal,v));absolute=math.fsum(abs(a*b) for a,b in zip(normal,v));expected=spec['expected_native_adjoint_response'][i][20]
        with localcontext() as ctx:
            ctx.prec=70;decimal=sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(normal,v)),Decimal(0))
        tol=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(expected);error=abs(float(decimal)-expected)
        rows.append(dict(metric=metric,expected_existing_parameter_map_adjoint=expected,observed_saved_output_normal_pairing=observed,independent_Decimal70_pairing=str(decimal),absolute_error=error,original_numeric_limit=tol,error_over_original_limit=error/tol,passed=error<=tol,
            absolute_product_sum=absolute,cancellation_ratio=absolute/max(abs(expected),abs(float(decimal)),1e-300),original_arithmetic_agreement_limit=protocol['dot_abs_tolerance']+protocol['dot_rel_tolerance']*absolute,raw20_support_indices=[j for j,a in enumerate(coeff) if a]))
    budget();failed=[r for r in rows if not r['passed']]
    report=dict(status='STOP_E405_SAVED_ARRAY_FAILURE_LOCALIZED_NOT_ADMITTED',source_binding=p.snapshot(SOURCE)['binding'],original_case_total_seconds=co['total_seconds'],original_case_failed_status_preserved=True,actual_native28_checks_diagnosed=28,passed_count=28-len(failed),failed_count=len(failed),failed_rows=failed,all_rows=rows,
        extra_composite_pairing=p.load('extra_composite_adjoint_review_v1.json'),
        interpretation='CPU high-precision summation of saved output-normal and actual JVP arrays diagnoses the mismatch without retrying AD, generating outputs, changing any tolerance or admitting a column. Large cancellation is evidence of numerical sensitivity, not by itself proof of its cause or an implementation bug.',
        diagnostic_seconds=time.monotonic()-began,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_solves=0,new_parameter_points=0,new_updates=0,new_column_admitted=False)
    b=p.save('saved_native28_failure_localization_v1.json',report)
    print(json.dumps(dict(status=report['status'],binding=b,failed_count=len(failed),failed=[dict(metric=r['metric'],error=r['absolute_error'],limit=r['original_numeric_limit'],ratio=r['error_over_original_limit']) for r in failed],diagnostic_seconds=report['diagnostic_seconds'])),flush=True)
if __name__=='__main__':main()
