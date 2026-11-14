"""NumPy-only cached affine DC/AC prototype; no runtime or training entry.

The frozen C32 head supplies features. Two zero-initialized affine increments
have disjoint parameters. A supplied free-frame mask, never labels, defines
centering; known frames receive zero increment. All values are local probes.
"""
import numpy as np


def features(hidden,w1,b1,free_mask):
    x=np.asarray(hidden,dtype=np.float64)
    mask=np.asarray(free_mask)
    if x.shape!=(34,512) or mask.shape!=(34,) or mask.dtype!=np.bool_ or mask.sum()<2:
        raise ValueError('One cached34-frame hidden array and explicit free mask required')
    if w1.shape!=(64,512) or b1.shape!=(64,) or not all(np.isfinite(a).all() for a in (x,w1,b1)):
        raise ValueError('Bound finite C32 first affine block required')
    h=x@w1.T+b1
    a=h/(1+np.exp(-h))
    mean=a[mask].mean(axis=0,keepdims=True)
    dc=np.zeros_like(a);ac=np.zeros_like(a)
    dc[mask]=mean;ac[mask]=a[mask]-mean
    return a,dc,ac


def cotangents(g,dc,ac,free_mask):
    if g.shape!=(34,24) or dc.shape!=(34,64) or ac.shape!=(34,64):
        raise ValueError('Cached arm gradient/feature shapes required')
    return g.T@dc,g[free_mask].sum(axis=0),g.T@ac


def tangent(dc,ac,free_mask,directions):
    ud,bd,ua=directions
    if ud.shape!=ua.shape or ud.shape!=(24,64) or bd.shape!=(24,):
        raise ValueError('Disjoint24x64 DC/AC blocks and24 DC bias required')
    constant=dc@ud.T
    constant[free_mask]+=bd
    variable=ac@ua.T
    return constant,variable
