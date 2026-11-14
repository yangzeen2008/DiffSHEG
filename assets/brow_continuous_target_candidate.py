# -*- coding: utf-8 -*-
"""Offline E100 scalar-brow target candidate; never a production transform."""
import numpy as np

PREFIX,COMMIT_END,TOTAL=20,30,34
FIDELITY_CAP=.03
RANGE_TOL=1e-6
MIN_RETAINED_MEAN_ENERGY=.5
MAX_JERK_RATIO=1.5
JERK_FLOOR=1e-4
AMPLITUDE_BOUNDS=(.8,1.2)


def taper():
    # First three free endpoints keep the constant offset, preserving discrete
    # derivatives through order3 at entry. All four lookahead frames reach GT.
    w=np.ones(34,dtype=np.float64)
    u=np.arange(1,8,dtype=np.float64)/8
    w[23:30]=1-(10*u**3-15*u**4+6*u**5)
    w[30:]=0
    return w


def build(gt,history,face_mean,face_std):
    assert gt.shape[1:]==(34,192) and history.shape==(len(gt),20,192)
    gm=gt[:,:,141:146].astype(np.float64)*face_std[:5]+face_mean[:5]
    hm=history[:,:,141:146].astype(np.float64)*face_std[:5]+face_mean[:5]
    assert gm.min()>=-RANGE_TOL and gm.max()<=1+RANGE_TOL
    delta=(hm-gm[:,:20]).mean(axis=1)
    w=taper(); shift=w[None,:,None]*delta[:,None,:]
    bounds=np.full_like(shift,np.inf)
    positive,negative=shift>0,shift<0
    bounds[positive]=(1+RANGE_TOL-gm[positive])/shift[positive]
    bounds[negative]=(-RANGE_TOL-gm[negative])/shift[negative]
    range_scale=np.maximum(0,np.minimum(1,bounds.min(axis=(1,2))))
    raw_commit_rms=np.sqrt(np.mean(shift[:,20:30]**2,axis=(1,2)))
    fidelity_scale=np.minimum(1,FIDELITY_CAP/np.maximum(raw_commit_rms,1e-30))
    scale=np.minimum(range_scale,fidelity_scale)*(1-1e-9)
    variants={'gt':gt.copy()}
    hard=np.zeros(34);hard[:20]=1
    for name,weight,amount in [('hard_full',hard,np.ones(len(gt))),('taper_full',w,np.ones(len(gt))),('taper_bounded',w,scale)]:
        value=gt.copy()
        physical=gm+weight[None,:,None]*delta[:,None,:]*amount[:,None,None]
        value[:,:,141:146]=((physical-face_mean[:5])/face_std[:5]).astype(value.dtype)
        variants[name]=value
    return variants,{'delta_physical':delta,'scale':scale,'range_scale':range_scale,
        'fidelity_scale':fidelity_scale,'weights':w,'raw_commit_rms':raw_commit_rms}


def checks():
    gt=np.zeros((2,34,192),np.float32);gt[:,:,141:146]=.5
    history=gt[:,:20].copy();history[:,:,141:146]+=.1
    variants,meta=build(gt,history,np.zeros(51),np.ones(51))
    bound=variants['taper_bounded'];w=taper()
    assert np.all(w[:23]==1) and np.all(w[30:]==0) and np.all(np.diff(w)<=0)
    for order in (1,2,3):
        assert np.max(np.abs(np.diff(w,n=order)[20-order:20]))==0
    ids=[i for i in range(192) if i not in range(141,146)]
    np.testing.assert_array_equal(bound[:,:,ids],gt[:,:,ids])
    np.testing.assert_array_equal(bound[:,30:],gt[:,30:])
    assert np.max(np.sqrt(np.mean((bound[:,20:30,141:146]-.5)**2,axis=(1,2))))<=FIDELITY_CAP+1e-7
    assert bound[:,:,141:146].min()>=0 and bound[:,:,141:146].max()<=1
    assert np.all(meta['scale']>0) and np.all(meta['scale']<1)
    same,_=build(gt,gt[:,:20],np.zeros(51),np.ones(51))
    np.testing.assert_array_equal(same['taper_bounded'],gt)
    edge=gt.copy();edge[:,:,141:146]=0
    hist=edge[:,:20].copy();hist[:,:,141:146]=-.1
    limited,lim=build(edge,hist,np.zeros(51),np.ones(51))
    assert np.all(lim['range_scale']<2e-5)
    assert limited['taper_bounded'][:,:,141:146].min()>=-RANGE_TOL-1e-10
    return {'status':'PASS','cases':['discrete entry derivatives1to3 preserved','four lookahead frames return exactly',
        'nonbrow exact','per-window fidelity bound','zero-offset identity','negative boundary dose suppressed'],
        'candidate_is_mean_component_only':True}
