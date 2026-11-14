"""Five-map stable streaming with explicit shared-sum rounding and cancellation."""
import hashlib, math, os
from fractions import Fraction as F

KEYS = tuple(f'{case}_d{j}' for case in ('Scott','Wayne','rounded_sum','rounding_low') for j in range(3)) + (
    'Scott_norm2','Wayne_norm2','cross','rounded_sum_norm2','rounding_low_norm2','rounded_sum_low')


def stream(*,root,np,rows,layout,directions,budget,require,identity,plain,prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows)==5 and len(directions)==3,'Two covectors and exactly three existing directions')
    files=[];hashes=[hashlib.sha256() for _ in rows];named=[hashlib.sha256() for _ in rows]
    units=[hashlib.sha256() for _ in directions];terms={k:[] for k in KEYS};bounds={k:[] for k in KEYS}
    samples=[];sum_samples=[];dot=create_expanded_dot(np,samples);coordinates=0;chunks=0
    try:
        for row in rows:
            require(identity(plain(root/row['binding']['path']))==row['identity'],'Original five-map path identity')
            f=(root/row['binding']['path']).open('rb',buffering=0);files.append(f)
            require(identity(os.fstat(f.fileno()))==row['identity'],'Original five-map opened handle identity')
        for item in layout:
            require(item['offset']==coordinates and math.prod(item['shape'])==item['count'],'Exact shared named552 layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+units:h.update(header)
            for start in range(0,item['count'],262144):
                budget();count=min(262144,item['count']-start);values=[]
                for f,h,nh in zip(files,hashes,named):
                    value=np.fromfile(f,dtype='<f8',count=count)
                    require(value.size==count and np.isfinite(value).all() and np.max(np.abs(value),initial=0.)<1e100,'Finite complete binary64 slices')
                    raw=memoryview(value).cast('B');h.update(raw);nh.update(raw);values.append(value)
                vectors=[]
                for i,(raw,d) in enumerate(zip(values[2:],directions)):
                    require(d['direction_sign'] in (-1,1) and d['raw_normalizer']>0,'Frozen original direction sign and normalizer')
                    v=raw/d['raw_normalizer'] if d['direction_sign']==1 else (-raw)/d['raw_normalizer']
                    units[i].update(memoryview(v).cast('B'));vectors.append(v)
                a,b=values[:2];summed=a+b;bb=summed-a;low=(a-(summed-bb))+(b-bb)
                require(np.isfinite(summed).all() and np.isfinite(low).all(),'Bounded binary64 rounded sum and TwoSum remainder')
                if chunks==0:
                    for k in range(0,count,max(1,count//256)):
                        exact=F(float(a[k]))+F(float(b[k]));expanded=F(float(summed[k]))+F(float(low[k]))
                        require(exact==expanded,'Actual sampled shared sum and remainder exact')
                        sum_samples.append(dict(coordinate=k,exact_sum=str(exact),rounded_sum_exact=str(F(float(summed[k]))),rounding_remainder_exact=str(F(float(low[k])))))
                pairs=[(x,v) for x in (a,b,summed,low) for v in vectors]+[(a,a),(b,b),(a,b),(summed,summed),(low,low),(summed,low)]
                for key,(left,right) in zip(KEYS,pairs):
                    expansion,allowance,unused=dot(left,right,validate=chunks==0)
                    terms[key].extend(expansion);bounds[key].append(allowance)
                coordinates+=count;chunks+=1
                if prefix_only:break
            if prefix_only:break
        if not prefix_only:
            require(coordinates==156042224 and len(layout)==552 and all(not f.read(1) for f in files),'All five complete maps and EOFs')
            for row,h,nh in zip(rows,hashes,named):require(h.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==row['named_digest'],'Full raw and named map hashes')
            require([h.hexdigest() for h in units]==[d['direction_normalized_named_digest'] for d in directions],'All three actual rounded direction hashes')
        for row,f in zip(rows,files):
            require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'],'All original handles/path identities unchanged')
    finally:
        for f in files:f.close()
    products={k:math.fsum(terms[k]) for k in KEYS}
    allowances={k:math.nextafter(math.fsum(bounds[k])+2*math.ulp(products[k]),math.inf) for k in KEYS}
    return dict(products=products,arithmetic_allowances=allowances,coordinates=coordinates,bytes_read=coordinates*40,
        full_SHAs_verified=not prefix_only,prefix_only=prefix_only,original_handles_closed=all(f.closed for f in files),
        exact_product_checks=samples,exact_shared_sum_checks=sum_samples,rounded_sum_is_covector_not_parameter_direction=True)


def compare(result,seed,require,allow_prefix=False):
    require(result['original_handles_closed'] and (allow_prefix or result['full_SHAs_verified'] and not result['prefix_only']),'Only complete raw maps admit actual parameter information')
    products=result['products'];bounds=result['arithmetic_allowances'];norm_identity=(F(products['Scott_norm2'])+F(products['Wayne_norm2'])+2*F(products['cross'])
        -F(products['rounded_sum_norm2'])-2*F(products['rounded_sum_low'])-F(products['rounding_low_norm2']))
    identity_limit=sum((F(bounds[k])*factor for k,factor in (('Scott_norm2',1),('Wayne_norm2',1),('cross',2),('rounded_sum_norm2',1),('rounded_sum_low',2),('rounding_low_norm2',1))),F(0))
    require(abs(norm_identity)<=identity_limit,'Shared norm identity includes cross-case cancellation and actual coordinate-add rounding')
    pairs=[]
    if seed is not None:
        for label,case in zip(('Scott','Wayne'),seed['cases']):
            for j,reference in enumerate(case['composite_JVP_pairs']):
                key=label+'_d'+str(j);expected=F(reference['output_AD_exact_product'])
                error=abs(F(products[key])-expected);limit=F(reference['numeric_limit'])+F(bounds[key])
                require(error<=limit,'Each actual VJP dot same-case current JVP')
                pairs.append(dict(case_id=case['case_id'],direction_index=j,parameter_dot=products[key],exact_output_seed_reference=str(expected),error=float(error),numeric_limit=float(limit)))
        for j,reference in enumerate(seed['combined_JVP_pairs']):
            expected=F(reference['output_AD_exact_product']);actual=F(products['rounded_sum_d'+str(j)])+F(products['rounding_low_d'+str(j)])
            limit=F(reference['numeric_limit'])+F(bounds['rounded_sum_d'+str(j)])+F(bounds['rounding_low_d'+str(j)])
            require(abs(actual-expected)<=limit,'Shared unrounded sum adjoint accounts for coordinate-add remainder')
    require(products['rounded_sum_norm2']>=0,'Actual rounded shared covector squared norm nonnegative')
    return dict(per_case_adjoint_pairs=pairs,shared_norm_identity_residual_exact=str(norm_identity),shared_norm_identity_limit_exact=str(identity_limit),
        rounded_shared_gradient_squared_norm=products['rounded_sum_norm2'],rounded_shared_gradient_nonzero_resolved=products['rounded_sum_norm2']>bounds['rounded_sum_norm2'],
        shared_parameter_gradient_not_concatenated=True,coordinate_add_rounding_explicit=True,no_parameter_direction_generated=True,
        numerical_agreement_not_true_derivative_error_certificate=True,finite_quality_or_joint_feasibility_unknown=True)
