"""Current finite-response JSON only; no NumPy, tensors or model calls."""
import csv,hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'logs/c010_temporal_suffix_response_CPU_20261108_v1'
OUT=ROOT/'logs/c010_suffix_transfer_JSON_20261108_v1'

def close(a,b,label):
    if abs(a-b)>1e-10*max(1.,abs(a),abs(b)):raise ValueError(label+': '+str((a,b)))

def main():
    if OUT.exists():
        assert {p.name for p in OUT.iterdir()}<={'initial_source_preserved.py','initial_path_STOP.json'},'Refuse used/unknown analysis outputs'
    else:OUT.mkdir(exist_ok=False)
    raw=(B/'measurements.json').read_bytes();digest=hashlib.sha256(raw).hexdigest()
    final=json.loads((B/'final_state.json').read_text())
    expected=next(v for v in final['bindings'] if v['path'].replace(chr(92),'/').endswith('/measurements.json'))
    assert len(raw)==expected['bytes'] and digest==expected['sha256']
    data=json.loads(raw)['payload'];plan=json.loads((B/'plan.json').read_text())
    assert data['strong_relative_retention_supported'] is False and len(data['rows'])==8
    arms=set(plan['design']['coordinate_ids']);groups=plan['coordinate_groups']
    leaves=['trunk','left_arm','right_arm','left_fingers','right_fingers']
    assert set().union(*(set(groups[g]) for g in leaves))==set(groups['all_gesture'])
    assert sum(len(groups[g]) for g in leaves)==len(groups['all_gesture'])
    assert set(groups['face'])|set(groups['all_gesture'])==set(groups['all_motion'])
    def basis(mode,n):
        # Same original34-frame direction, restricted to current n-frame support.
        return [math.sqrt(2/34)*math.cos(math.pi*(f+.5)*mode/34) for f in range(n)]
    def transform(values):
        n=len(values)
        return [math.sqrt((1 if k==0 else 2)/n)*math.fsum(values[f]*math.cos(math.pi*(f+.5)*k/n) for f in range(n)) for k in range(n)]
    def bands(energies,n):
        total=math.fsum(energies)
        parts={name:math.fsum(e for k,e in enumerate(energies) if lo<=k*15/(2*n) and (k*15/(2*n)<hi or name=='3to7p5')) for name,lo,hi in [('0to1',0,1),('1to3',1,3),('3to7p5',3,7.5)]}
        close(math.fsum(parts.values()),total,'Band partition')
        return dict(total_energy=total,DC_energy=energies[0],band_energy=parts,band_fractions={k:v/total if total>0 else None for k,v in parts.items()})
    group_rows=[];summaries=[];matrices={};closure_errors=[]
    for row in data['rows']:
        source,mode,eps=row['source'],row['mode'],row['epsilon']
        for n in (34,30):
            cells={r['group']:r for r in row['groups'] if r['support']==[0,n]}
            assert len(cells)==10
            energy={name:[len(groups[name])*p for p in cell['DCT_power']] for name,cell in cells.items()}
            totals={name:math.fsum(e) for name,e in energy.items()}
            for name,cell in cells.items():
                assert len(energy[name])==n and all(e>=0 for e in energy[name])
                close(totals[name],cell['response_norm']**2,'Response Parseval '+name)
                input_coeff=transform(basis(mode,n));count=len(arms.intersection(groups[name]))
                input_energy=[count/24*c*c for c in input_coeff]
                close(math.fsum(input_energy),cell['input_direction_norm']**2,'Restricted input identity '+name)
                observed=bands(energy[name],n);reference=bands(input_energy,n)
                group_rows.append(dict(source=source,epsilon=eps,input_mode=mode,group=name,support=[0,n],
                    response=observed,analytic_restricted_input=reference,
                    same_DCT_index_fraction=energy[name][mode]/totals[name] if n==34 and totals[name]>0 else None,
                    same_DCT_index_applicable=n==34,input_zero=count==0))
            for k in range(n):
                close(energy['all_motion'][k],energy['all_gesture'][k]+energy['face'][k],'Gesture/face energy')
                close(energy['all_gesture'][k],math.fsum(energy[name][k] for name in leaves),'Gesture leaves')
                close(energy['face'][k],energy['mouth_jaw'][k]+energy['other_face'][k],'Face leaves')
            arm_energy=[a+b for a,b in zip(energy['left_arm'],energy['right_arm'])]
            arm_total=math.fsum(arm_energy);all_total=totals['all_motion']
            close(arm_total,cells['left_arm']['response_norm']**2+cells['right_arm']['response_norm']**2,'Arm norm sum')
            a=cells['all_motion']['signed_cross_projections'];proj=[a['1'],a['33']]
            d1,d33=basis(1,n),basis(33,n)
            g11=math.fsum(v*v for v in d1);g22=math.fsum(v*v for v in d33);g12=math.fsum(a*b for a,b in zip(d1,d33));det=g11*g22-g12*g12
            assert det>0
            projection_energy=(g22*proj[0]**2-2*g12*proj[0]*proj[1]+g11*proj[1]**2)/det
            assert -1e-10<=projection_energy<=arm_total+1e-10
            summary=dict(source=source,epsilon=eps,input_mode=mode,support_frames=n,arm_response_norm=math.sqrt(arm_total),all_response_norm=math.sqrt(all_total),
                outside_arm_normalized_energy_fraction=(all_total-arm_total)/all_total,
                trunk_energy_fraction=totals['trunk']/all_total,
                finger_energy_fraction=(totals['left_fingers']+totals['right_fingers'])/all_total,
                face_energy_fraction=totals['face']/all_total,
                arm_DC_fraction=arm_energy[0]/arm_total,
                arm_high_3to7p5_fraction=bands(arm_energy,n)['band_fractions']['3to7p5'],
                arm_low_0to1_fraction=bands(arm_energy,n)['band_fractions']['0to1'],
                arm_same_DCT_index_fraction=arm_energy[mode]/arm_total if n==34 else None,
                primary_two_direction_projection_fraction=projection_energy/arm_total,
                input_Gram=dict(g11=g11,g22=g22,g12=g12),
                signed_low_projection=proj[0],signed_high_projection=proj[1],
                analytic_input_high_fraction=bands([c*c for c in transform(basis(mode,n))],n)['band_fractions']['3to7p5'])
            close(summary['outside_arm_normalized_energy_fraction'],summary['trunk_energy_fraction']+summary['finger_energy_fraction']+summary['face_energy_fraction'],'Outside arm partition')
            if n==34:
                gate_case=next(c for c in data['case_decisions'] if c['source']==source)
                gate_eps=next(c for c in gate_case['relative_retention'] if c['epsilon']==eps)
                close(summary['arm_response_norm'],gate_eps['low_arm_response_norm' if mode==1 else 'high_arm_response_norm'],'Original gate norm exactly preserved')
            summaries.append(summary)
            matrices.setdefault((source,eps,n),{})[mode]=proj
    matrix_rows=[dict(source=s,epsilon=e,support_frames=n,output_rows=[1,33],input_columns=[1,33],matrix=[[v[1][0],v[33][0]],[v[1][1],v[33][1]]],
                      interpretation='signed projections;30-frame truncated input basis is nonorthonormal, see Gram') for (s,e,n),v in matrices.items()]
    assert len(summaries)==16 and len(group_rows)==160 and len(matrix_rows)==8
    result=dict(status='COMPLETE_CURRENT_SCALAR_TRANSFER_ANALYSIS_NOT_NEW_MODEL_OR_QUALITY',input_SHA256=digest,group_support_cells=160,summary_cells=16,
        summaries=summaries,group_results=group_rows,signed_transfer_matrices=matrix_rows,
        original_case_decisions=data['case_decisions'],original_strong_gate=False,
        verified=['160 response Parseval identities','160 restricted-input basis norms','Per-frequency disjoint body and face partitions','16 body energy closures','All primary arm norms equal original frozen gate values','30-frame Gram correction for two-direction projection'],
        caveats=['Normalized response energy shares are not physical costs or coordination scores','DCT34 and DCT30 use different bases; a k33 label cannot be copied into the30-frame DCT','30-frame truncation causes input spectral leakage even without a model','No phase of the whole response retained, only two signed direction projections','Existing2000 forwards carried as evidence; additional model calls0, not2000 new calls'],
        additional_model_calls=0,additional_motion_array_reads=0,new_quality_scores=0)
    with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2)
    with (OUT/'summary.csv').open('x',newline='') as f:
        fields=[k for k in summaries[0] if k!='input_Gram'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in summaries)
    print(json.dumps(dict(status=result['status'],primary=[s for s in summaries if s['support_frames']==34],matrices=[m for m in matrix_rows if m['support_frames']==34 and m['epsilon']==.05])))

if __name__=='__main__':main()
