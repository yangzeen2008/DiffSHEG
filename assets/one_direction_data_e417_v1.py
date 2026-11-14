"""Bound full-map streaming and archived-only output/adjoint review; no AD calls."""
import hashlib
import math
import os
from decimal import Decimal, localcontext


def stream(row, layout, np, root, common, budget, consume=None, named_digest=None):
    """One named tensor at a time; hash original bytes before any normalization."""
    path=root/row['binding']['path'];common.require(common.identity(common.plain(path))==row['identity'],'Original map identity')
    raw_hash=hashlib.sha256();named=hashlib.sha256();squared=[];count=0
    with path.open('rb') as f:
        common.require(common.identity(os.fstat(f.fileno()))==row['identity'],'Original map handle')
        for item in layout:
            budget();common.require(item['offset']==count,'Complete original named coordinate order')
            value=np.fromfile(f,dtype='<f8',count=item['count'])
            common.require(value.size==item['count'] and np.isfinite(value).all(),'Every real map coordinate finite and present')
            raw=memoryview(value).cast('B');raw_hash.update(raw)
            named.update(item['name'].encode()+str(tuple(item['shape'])).encode());named.update(raw)
            squared.append(float(value@value));count+=value.size
            if consume is not None:consume(item,value.reshape(item['shape']))
        common.require(count==156042224 and not f.read(1),'Complete156M coordinates and EOF')
        common.require(common.identity(os.fstat(f.fileno()))==row['identity'],'Stable original map handle after read')
    common.require(common.identity(common.plain(path))==row['identity']
        and raw_hash.hexdigest()==row['binding']['sha256'],'Full original raw SHA and identity')
    if named_digest is not None:common.require(named.hexdigest()==named_digest,'Every original named parameter digest')
    budget()
    return dict(binding=row['binding'],named_digest=named.hexdigest(),coordinates=count,
        squared_norm=math.fsum(squared),full_SHA_verified=True,all_named_coordinates_verified=True)


def archived_normal_review(np, normals, spec, require):
    require(normals.shape==(20,1,60,192) and normals.dtype==np.float64 and np.isfinite(normals).all(),'Complete20 archived normals')
    perm=spec['permutation_archive_rows_to_current20'];require(sorted(perm)==list(range(20)),'Explicit archive permutation')
    raw=normals[perm]
    require([hashlib.sha256(q.tobytes()).hexdigest() for q in raw]==spec['raw_normal_sha256_in_current_order'],'All20 original normal row SHAs')
    W=np.array(spec['recovery28_from_current20']);f=np.array(spec['native_chain_factors'])
    require(W.shape==(28,20) and f.shape==(28,),'Original28 recovery and local native chain factors')
    return f[:,None]*W


def review_capture(np, captured, archive, normals, spec, protocol, budget, require, *, direction_index=0):
    """Actual observations only; no generated/fake tangent accepted by preflight."""
    primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')}
    tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
    expected={k[16:]:v for k,v in archive.items() if k.startswith('fixed_candidate_')}
    require(len(captured)==22 and set(primal)==set(expected) and len(primal)==13 and len(tangent)==9,'All22 actual arrays, no partial capture')
    require(set(tangent)=={'committed',*[f'window_{i}' for i in range(4)],*[f'prefix_{i}' for i in range(4)]},'All nine actual floating tangents')
    for name,p in primal.items():
        budget();old=expected[name]
        require(p.shape==old.shape and p.dtype==old.dtype and p.tobytes()==old.tobytes(),'Exact raw primal parity with original E346 on all13 arrays')
    for name,t in tangent.items():
        require(t.shape==primal[name].shape and t.dtype==primal[name].dtype and np.isfinite(t).all(),'Complete finite actual tangent with original dtype')
    require(not tangent['prefix_0'].any() and not primal['prefix_0'].any() and not primal['mask_0'].any(),'Initial constant empty history only')
    for i in range(4):
        mask=primal[f'mask_{i}'];require(np.array_equal(tangent[f'window_{i}'][mask],tangent[f'prefix_{i}'][mask]),'Known tangent identity')
        if i:require(np.array_equal(tangent[f'prefix_{i}'][:,:20],tangent[f'window_{i-1}'][:,10:30]),'All three internal history tangents live')
    require(np.array_equal(tangent['committed'],np.concatenate([tangent['window_0'][:,:30]]+[tangent[f'window_{i}'][:,20:30] for i in range(1,4)],axis=1)),'Exact tangent commit assembly')
    coeff=archived_normal_review(np,normals,spec,require);raw=normals[spec['permutation_archive_rows_to_current20']].reshape(20,-1)
    observed=tangent['committed'].reshape(-1);q=coeff@raw
    expected_response=np.array(spec['actual_stable_expected_native28'])
    with localcontext() as ctx:
        ctx.prec=100
        dots=[]
        for r in raw:
            budget()
            dots.append(sum((Decimal.from_float(float(a))*Decimal.from_float(float(b))
                for a,b in zip(r,observed)),Decimal(0)))
    rows=[]
    for k,(normal,want) in enumerate(zip(q,expected_response)):
        budget();value=float(normal@observed)
        # Independent decimal evaluation of the same frozen20-normal recovery.
        # Decimal.from_float preserves exact Float64 input values, not rounded strings.
        with localcontext() as ctx:
            ctx.prec=100
            independent=Decimal.from_float(float(spec['native_chain_factors'][k]))*sum((Decimal.from_float(float(a))*b for a,b in zip(spec['recovery28_from_current20'][k],dots)),Decimal(0))
        independent_float=float(independent)
        diagnostic_BLAS_value=value
        arithmetic_error=abs(value-independent_float)
        value=independent_float
        arithmetic_limit=protocol['dot_abs_tolerance']+protocol['dot_rel_tolerance']*float(np.abs(normal*observed).sum())
        tolerance=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(float(want))
        require(math.isfinite(value) and arithmetic_error<=arithmetic_limit,'Independent CPU Decimal60 dot agreement')
        rows.append(dict(metric=spec['metric_order'][k],observed_JVP_adjoint=value,diagnostic_BLAS_adjoint=diagnostic_BLAS_value,independent_Decimal60_adjoint=independent_float,
            expected_existing_VJP_adjoint=float(want),absolute_error=abs(value-float(want)),numerical_tolerance=tolerance,
            passed=abs(value-float(want))<=tolerance,independent_dot_error=arithmetic_error,independent_dot_tolerance=arithmetic_limit))
    require(all(row['passed'] for row in rows),'All28 existing VJP versus actual JVP adjoints must pass original frozen numerical tolerances')
    return dict(status='PASS_ONE_REAL_DIRECTION_ALL13_PRIMALS_AND28_ADJOINTS',rows=rows,
        primal_arrays_exact=13,internal_history_tangents_checked=3,adjoints_passed=28,
        actual_committed_tangent_norm=float(np.linalg.norm(observed)),no_new_quality_or_training_admission=True)
