"""Exact formal scalar identities; formal rank is not parameter-gradient rank."""
from fractions import Fraction as F
def add_scaled(out,row,scale):
    if not scale:return
    for key,value in row.items():
        new=out.get(key,F(0))+scale*value
        if new:out[key]=new
        elif key in out:del out[key]
def mse_features(row):
    stencils=row['stencils'];ids=row['group_indices'];weight=F(1,len(stencils)*len(ids))
    return {('M',row['component'],tuple(stencil),i):weight for stencil in stencils for i in ids}
def energy_features(row,native):
    start,stop=row['span'];kind=row['amplitude_kind'];group=row['group']
    component='gesture_pose' if kind.startswith('gesture') else 'face_reconstruction'
    ids=native['component_mse/%s/full/%s'%(component,group)]['group_indices']
    # Ordered gesture distances have two symmetric copies; diagonal logs vanish.
    # Facial population variance is pairwise squared difference /(2*n*n).
    weight=F(2 if kind.startswith('gesture') else 1,(stop-start)**2*len(ids))
    family='P' if kind.startswith('gesture') else 'F'
    return {(family,i,j,k):weight for i in range(start,stop) for j in range(i+1,stop) for k in ids}
def primitive_features(row,native):
    if row['family']=='MSE':return mse_features(native[row['key']])
    if row['family']=='amplitude_energy':return energy_features(native[row['lineage']['native']],native)
    if row['family']=='transition_energy':
        r=row['lineage'];return {('P',r['frame_from'],r['frame_to'],r['joint_index']):F(1)}
    raise ValueError('Unexpected certificate primitive family')
def known_features(metric,native):
    row=native[metric]
    if row['kind']=='native_component_MSE':return mse_features(row)
    if row['kind']=='native_absolute_amplitude_error':return energy_features(row,native)
    raise ValueError('Known bank scalar type')
def build_basis(rows,check):
    basis=[]
    for i,original in enumerate(rows):
        check();residual,coeff=reduce_row(original,basis,20)
        if not residual:continue
        pivot=min(residual);scale=residual[pivot]
        normal={k:v/scale for k,v in residual.items()};comb=[-v/scale for v in coeff];comb[i]+=1/scale
        basis.append((pivot,normal,comb))
    return basis
def reduce_row(row,basis,n):
    remaining=dict(row);coeff=[F(0)]*n
    for pivot,normal,comb in basis:
        value=remaining.get(pivot,F(0))
        if value:
            add_scaled(remaining,normal,-value)
            coeff=[a+value*b for a,b in zip(coeff,comb)]
    return remaining,coeff
