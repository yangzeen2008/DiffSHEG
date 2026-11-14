"""One affected stdlib control actor; no arrays, numerical frameworks or Q."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import psutil
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v1'
spec=importlib.util.spec_from_file_location('physical_definition_only',ROOT/'assets/measure_c010_current_four_corner_signed_support_v1.py')
W=importlib.util.module_from_spec(spec);spec.loader.exec_module(W)

def main():
    plan=json.loads((P/'plan.json').read_text('utf-8'));base=P/'controls';base.mkdir(exist_ok=False);run=base/'run';run.mkdir();(run/'cases').mkdir()
    bound=base/'input.bin';bound.write_bytes(b'one opaque fake byte input')
    names=['fake_case_AE.json'];io=W.ScopedIO(run,[bound],[Path(W.__file__)],names,[ROOT/'.venv',sys.base_prefix])
    checks=[]
    def passed(name,condition):assert condition,name;checks.append(name)
    mask=W.pair_block_mask();inside=sum(map(sum,mask));passed('600within3000cross',inside==600 and 3600-inside==3000)
    passed('self60included',sum(mask[i][i]for i in range(60))==60)
    passed('block_boundary_not_window',mask[0][9]and not mask[9][10]and mask[30][39]and not mask[29][30])
    inside_values=[(i-j)**2 for i in range(60)for j in range(60)if mask[i][j]]
    cross_values=[(i-j)**2 for i in range(60)for j in range(60)if not mask[i][j]]
    full=(math.fsum(inside_values)+math.fsum(cross_values))/3600
    passed('partition_reduction_indexing',math.isclose(full,math.fsum(inside_values)/600/6+math.fsum(cross_values)/3000*5/6,rel_tol=1e-12,abs_tol=1e-12))
    passed('new30_excludes_D00',sum(x['track']!='EE'for x in plan['cases'])==30)
    passed('40current_case_slots',len({(x['case_id'],x['track'])for x in plan['cases']})==40)
    passed('D00_NPZ_not_readable',not any(x['path'].endswith('_EE.npz')for x in plan['input_bindings']))
    passed('explicit_new1680_carry560',plan['new_rows']==1680 and plan['carried_rows']==560)
    me=psutil.Process();identity=dict(pid=me.pid,create_time=me.create_time())
    sys.addaudithook(io.audit)
    passed('actual_bound_read',bound.read_bytes()==b'one opaque fake byte input')
    packet=run/'cases/fake_case_AE.json'
    with packet.open('x',encoding='utf-8')as f:f.write('{"fixture":true}')
    passed('actual_current_case_write',packet.exists())
    try:packet.open('x').close()
    except FileExistsError:checks.append('exclusive_retry_rejected')
    else:raise AssertionError('Case overwrite retry allowed')
    for label,path,mode in [('old_D00_array_denied',ROOT/'logs/old/case_EE.npz','rb'),
        ('weight_read_denied',ROOT/'checkpoints/fake.tar','rb'),('unknown_output_denied',run/'unknown.json','x'),
        ('input_write_denied',bound,'w'),('old_output_write_denied',base/'outside.json','x')]:
        try:path.open(mode).close()
        except PermissionError:checks.append(label)
        else:raise AssertionError(label)
    try:(base/'outside_dir').mkdir()
    except PermissionError:checks.append('mkdir_mutation_denied')
    else:raise AssertionError('Unowned directory mutation allowed')
    passed('no_framework_import',not any(x in sys.modules for x in ('torch','numpy')))
    result=dict(status='AFFECTED_STDLIB_CONTROLS_COMPLETE_NOT_PHYSICAL_Q',identity=identity,checks=checks,
        new_model_arrays_GT_metrics_Q_calls=0,fixture_bytes_not_arrays=True)
    with (run/'result.json').open('x',encoding='utf-8')as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
