"""Shared fixed negative-gradient rounding and streaming reference; no import work."""
import hashlib,math,os
from fractions import Fraction as F


def rounded_direction(value,normalizer):return -value/normalizer


def stream_reference(*,root,np,row,layout,normalizer,budget,require,identity,plain,prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(normalizer>0 and math.isfinite(normalizer),'Frozen positive binary64 normalizer')
    samples=[];dot=create_expanded_dot(np,samples);sha=hashlib.sha256();named=hashlib.sha256();unit=hashlib.sha256()
    terms=[[],[]];bounds=[[],[]];coords=0;chunks=0;path=root/row['binding']['path']
    require(identity(plain(path))==row['identity'],'Original current gradient path identity')
    with path.open('rb',buffering=0) as f:
        require(identity(os.fstat(f.fileno()))==row['identity'],'Original current gradient handle identity')
        for item in layout:
            require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Full original named topology')
            header=item['name'].encode()+str(tuple(item['shape'])).encode();named.update(header);unit.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);g=np.fromfile(f,dtype='<f8',count=n)
                require(g.size==n and np.isfinite(g).all() and np.max(np.abs(g),initial=0.)<1e100,'Finite original current gradient coordinates')
                raw=memoryview(g).cast('B');sha.update(raw);named.update(raw)
                d=rounded_direction(g,normalizer);require(np.isfinite(d).all() and np.max(np.abs(d),initial=0.)<1e100,'Safe actual rounded negative coordinates')
                unit.update(memoryview(d).cast('B'))
                for j,right in enumerate((g,d)):
                    e,b,unused=dot(d,right,validate=chunks==0);terms[j].extend(e);bounds[j].append(b)
                if chunks==0:
                    for k in range(0,n,max(1,n//256)):
                        require(float(d[k]).hex()==((-float(g[k]))/normalizer).hex(),'NumPy and native binary64 division/unary-negation bits identical')
                coords+=n;chunks+=1
                if prefix_only:break
            if prefix_only:break
        if not prefix_only:
            require(coords==156042224 and len(layout)==552 and not f.read(1),'Every current raw coordinate/name/EOF')
            require(sha.hexdigest()==row['binding']['sha256'] and named.hexdigest()==row['named_digest'],'Full current raw SHA and name/shape digest')
        require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(path))==row['identity'],'Original map handle/path unchanged')
    products=[math.fsum(v) for v in terms];allow=[math.nextafter(math.fsum(b)+2*math.ulp(v),math.inf) for b,v in zip(bounds,products)]
    if not prefix_only:require(products[0]<0 and abs(products[1]-1)<=1e-10,'Actual self reference negative and rounded norm near1')
    return dict(status='PREFIX_ONLY_CURRENT_GRADIENT_ARITHMETIC' if prefix_only else 'COMPLETE_FULL_CURRENT_GRADIENT_STABLE_REFERENCE',
        source_gradient_binding=row['binding'],source_gradient_named_digest=row['named_digest'],normalizer=normalizer,
        direction_sign=-1,rounded_direction_named_digest=unit.hexdigest(),self_adjoint=products[0],self_arithmetic_allowance=allow[0],
        rounded_direction_squared_norm=products[1],norm_arithmetic_allowance=allow[1],coordinates=coords,bytes_read=coords*8,
        full_raw_SHA_and_named_verified=not prefix_only,prefix_only=prefix_only,original_handle_closed=f.closed,
        exact_coordinate_checks=samples,new_direction_file_exports=0,new_parameter_points=0,new_model_or_AD_calls=0)


def materialize(*,root,np,torch,device,row,layout,reference,budget,require,identity,plain):
    require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['source_gradient_binding']==row['binding'] and reference['source_gradient_named_digest']==row['named_digest'],'Only owned complete stable reference admits future GPU materialization')
    normalizer=reference['normalizer'];sha=hashlib.sha256();named=hashlib.sha256();unit=hashlib.sha256();state={};coords=0;norms=[]
    path=root/row['binding']['path'];require(identity(plain(path))==row['identity'],'Original current gradient identity before GPU read')
    with path.open('rb',buffering=0) as f:
        require(identity(os.fstat(f.fileno()))==row['identity'],'Original opened gradient handle')
        for item in layout:
            budget();require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Same552 parameter topology')
            header=item['name'].encode()+str(tuple(item['shape'])).encode();named.update(header);unit.update(header)
            target=torch.empty(tuple(item['shape']),dtype=torch.float64,device=device);flat=target.reshape(-1)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);raw=np.fromfile(f,dtype='<f8',count=n)
                require(raw.size==n and np.isfinite(raw).all(),'Full source gradient chunk')
                data=memoryview(raw).cast('B');sha.update(data);named.update(data);d=rounded_direction(raw,normalizer)
                require(np.isfinite(d).all(),'Actual rounded tangent finite');unit.update(memoryview(d).cast('B'));norms.append(float(np.sum(d*d)))
                flat[start:start+n].copy_(torch.from_numpy(d).to(device));coords+=n
            state[item['name']]=target
        require(coords==156042224 and len(state)==552 and not f.read(1),'One full original topology temporary tangent')
        require(identity(os.fstat(f.fileno()))==row['identity'],'Original gradient handle unchanged')
    require(f.closed and identity(plain(path))==row['identity'] and sha.hexdigest()==row['binding']['sha256']
        and named.hexdigest()==row['named_digest'] and unit.hexdigest()==reference['rounded_direction_named_digest'],'Raw/named and actual rounded tangent bytes match CPU full reference')
    require(abs(math.fsum(norms)-reference['rounded_direction_squared_norm'])<=1e-10,'Actual temporary tangent norm agrees with stable CPU reference')
    return state,dict(status='COMPLETE_TEMPORARY_CURRENT_NEGATIVE_GRADIENT_TANGENT',direction_sign=-1,source_gradient_binding=row['binding'],
        source_gradient_named_digest=named.hexdigest(),normalizer=normalizer,rounded_direction_named_digest=unit.hexdigest(),
        full_SHA_verified=True,original_handle_closed=True,coordinates=coords,named_parameters=552,new_direction_file_exports=0,new_parameter_points=0)


def review_native3(*,np,captured,q_arrays,seed,packet,response,reference,numeric,require):
    q=q_arrays['cotangent'];qa=q_arrays['independent_cotangent'];native=q_arrays['independent_native_cotangents'];v=captured['tangent_committed']
    require(q.shape==qa.shape==v.shape==(1,60,192) and native.shape==(3,1,60,192),'Exact current full output topology')
    require(captured['primal_committed'].tobytes()==q_arrays['original_anchor_committed'].tobytes(),'Wayne seed at identical current output, never Scott')
    def exact(a,b):return sum((F(float(x))*F(float(y)) for x,y in zip(a.ravel(),b.ravel())),F())
    actual=exact(q,v);independent=exact(qa,v);expected=F(reference['self_adjoint'])
    limit=numeric['self_adjoint_abs']+numeric['self_adjoint_rel']*abs(reference['self_adjoint'])+reference['self_arithmetic_allowance']
    require(float(abs(actual-expected))<=limit,'Full parameter self reference versus actual current Wayne q dot JVP')
    rows={r['metric']:r for r in response['native_rows']};terms=[];weighted=F();weighted_limit=0.
    for i,term in enumerate(packet['primitive_terms']):
        row=rows[term['key']];pair=exact(native[i],v);allow=numeric['self_adjoint_abs']+numeric['self_adjoint_rel']*abs(row['plus_derivative'])
        require(row['value']==term['actual_native_value'] and row['cap']==term['native_cap'] and float(abs(pair-F(row['plus_derivative'])))<=allow,'Original individual native value/cap and independent cotangent pairing')
        coefficient=term['actual_signed_Float64_scalar_coefficient'];weighted+=F(coefficient)*F(row['plus_derivative']);weighted_limit+=abs(coefficient)*allow
        terms.append(dict(metric=term['key'],native_derivative=row['plus_derivative'],independent_cotangent_exact_product=str(pair),numeric_limit=allow))
    q_allow=math.fsum((1e-10+1e-8*abs(float(a)))*abs(float(b)) for a,b in zip(qa.ravel(),v.ravel()))
    require(float(abs(actual-independent))<=q_allow and float(abs(actual-weighted))<=weighted_limit+q_allow,'Actual q, independent q and original Float64-weighted native responses agree')
    return dict(status='PASS_CURRENT_WAYNE_NATIVE3_AND_STABLE_SELF_ADJOINT',actual_q_dot_JVP_exact=str(actual),actual_q_dot_JVP=float(actual),
        stable_parameter_self_reference=reference['self_adjoint'],self_error=float(abs(actual-expected)),self_numeric_limit=limit,
        independent_q_dot_JVP_exact=str(independent),weighted_native_response_exact=str(weighted),native3_rows=terms,
        weighted_native_numeric_limit=weighted_limit,output_seed_pairing_limit=q_allow,seed_binding=seed['array_binding'],
        true_network_derivative_error_not_certified=True,individual_native_improvements_not_implied_by_sum=True,finite_feasibility_unknown=True)
