"""Independent readback of actual stored sensitivities and branch identities."""
from pathlib import Path
import hashlib,json,math,os,time
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e472_original23_sensitivity_20261020'
OUT=ROOT/NS


def read(p):return json.loads((ROOT/p).read_bytes())


def check_binding(b):
    raw=(ROOT/b['path']).read_bytes()
    assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']


def main():
    start=time.monotonic();r=read(NS+'/CPU_audit_result_v1.json')
    for b in r['input_bindings']+r['artifact_bindings']+[r['source_binding']]:check_binding(b)
    inputs={Path(b['path']).name:b for b in r['input_bindings']}
    model=read(inputs['primitive_affine_contract23_v1.json']['path'])
    primitive=read(inputs['all5985_saved_stage_decomposition_v1.json']['path'])['rows']
    with np.load(ROOT/inputs['complete_response_arrays23_v1.npz']['path'],allow_pickle=False) as z:
        N=z['native_plus'].copy();C=z['conjunctive_matrix'].copy()
    nr=read(NS+'/all173_original23_projected_sensitivity_v1.json')['rows']
    fr=read(NS+'/failed11_coverage_conditioning_and_coupling_v1.json')
    for row in nr+fr['failed_sides']:
        g=(N if row in nr else C)[row['index']]
        assert row['anchor_plus23']==g.tolist()
        # Different accumulation route, with readback tolerance only.
        norm=math.sqrt(math.fsum(float(v)**2 for v in g))
        assert math.isclose(norm,row['anchor_projected_norm'],rel_tol=4e-15)
        assert row['max_absolute_column']==max(range(23),key=lambda j:abs(g[j]))
    F=C[[row['index'] for row in fr['failed_sides']]]
    Q=F/np.linalg.norm(F,axis=1)[:,None]
    # Gram eigenvalues provide a separate conditioning readback, not a solve.
    eigen=np.linalg.eigvalsh(Q@Q.T)
    condition=float(np.sqrt(eigen[-1]/eigen[0]))
    assert math.isclose(condition,fr['failed11_physical_spectrum']['condition_number'],rel_tol=1e-8)
    current=[i for i,x in enumerate(nr) if x['currently_passing']]
    original=[i for i,x in enumerate(nr) if x['originally_passing']]
    for a in fr['all46_existing_signed_axis_views']:
        j=a['existing_direction_index'];s=a['sign_view']
        assert sum(s*float(v)<0 for v in F[:,j])==a['failed_sides_improving']
        assert sum(s*float(N[i,j])>0 for i in current)==a['current163_native_positive_sensitivity_count']
        assert sum(s*float(N[i,j])>0 for i in original)==a['original147_native_positive_sensitivity_count']
    branches=read(NS+'/all77_nonlinear_native_branch_readback_v1.json')['rows'];by={g['metric']:g for g in model['native173_original_direct_guards']}
    for row in branches:
        g=by[row['metric']]
        if g['kind']=='native_absolute_amplitude_error':continue
        for stage,detail in row['stages'].items():
            if g['kind']=='native_absolute_face_extreme_error':
                pool=[p for p in model['primitive_rows'] if p['family']=='raw_face' and p['lineage']['channel_index'] in g['group_indices']]
                value=(min if g['extreme']=='min' else max)(primitive[p['index']][stage] for p in pool)
            else:
                pool=[p for p in model['primitive_rows'] if p['family']=='transition_energy' and p['lineage']['joint_index'] in g['group_indices'] and p['lineage']['frame_to'] in g['committed_endpoints']]
                value=max(primitive[p['index']][stage] for p in pool)
            assert value==detail['raw_extreme']
            assert [p['index'] for p in pool if primitive[p['index']][stage]==value]==detail['active_indices']
    def branch(b,stage):
        v=b['stages'][stage];return v.get('active_indices',v.get('abs_branch_sign'))
    changed_ap=sum(branch(b,'anchor')!=branch(b,'proxy') for b in branches)
    changed_pr=sum(branch(b,'proxy')!=branch(b,'actual') for b in branches)
    assert len(branches)==77 and changed_ap==4 and changed_pr==0
    for b in r['input_bindings']:check_binding(b)
    result=dict(status='PASS_E472_INDEPENDENT_SAVED_MATRIX_BRANCH_AND_GRAM_READBACK',native_rows=173,failed_sides=11,
                branch_rows=77,anchor_to_proxy_branch_changes=changed_ap,proxy_to_real_branch_changes=changed_pr,
                Gram_condition_readback=condition,condition_readback_relative_tolerance=1e-8,
                original_scientific_tolerance_unchanged=0,original_inputs_unchanged=True,
                new_GPU_calls=0,new_model_calls=0,new_points=0,new_solves=0,seconds=time.monotonic()-start)
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,sort_keys=True);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
