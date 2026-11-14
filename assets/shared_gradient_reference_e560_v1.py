"""Two-source add/negative-divide reference and materializer; no import work."""
import hashlib, math, os
from fractions import Fraction as F


def rounded_direction(first,second,normalizer):return -(first+second)/normalizer


def stream_reference(*,root,np,rows,layout,normalizer,budget,require,identity,plain,prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows)==2 and normalizer>0 and math.isfinite(normalizer),'Two ordered weighted source maps and frozen positive divisor')
    files=[];hashes=[hashlib.sha256(),hashlib.sha256()];named=[hashlib.sha256(),hashlib.sha256()];unit=hashlib.sha256()
    samples=[];sums=[];dot=create_expanded_dot(np,samples);terms=[[] for _ in range(7)];bounds=[[] for _ in range(7)];coords=0;chunks=0
    try:
        for row in rows:
            require(identity(plain(root/row['binding']['path']))==row['identity'],'Original ordered source map identity')
            f=(root/row['binding']['path']).open('rb',buffering=0);files.append(f)
            require(identity(os.fstat(f.fileno()))==row['identity'],'Original source map handle identity')
        for item in layout:
            require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Common552 named layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+[unit]:h.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);values=[]
                for f,h,nh in zip(files,hashes,named):
                    raw=np.fromfile(f,dtype='<f8',count=n)
                    require(raw.size==n and np.isfinite(raw).all() and np.max(np.abs(raw),initial=0.)<1e100,'Finite complete two-source slice')
                    data=memoryview(raw).cast('B');h.update(data);nh.update(data);values.append(raw)
                a,b=values;h=a+b;bb=h-a;low=(a-(h-bb))+(b-bb);d=rounded_direction(a,b,normalizer)
                require(np.isfinite(d).all(),'Finite rounded shared direction');unit.update(memoryview(d).cast('B'))
                if chunks==0:
                    for k in range(0,n,max(1,n//256)):
                        require(F(float(h[k]))+F(float(low[k]))==F(float(a[k]))+F(float(b[k])),'Exact sampled source-add remainder')
                        require(float(d[k]).hex()==((-(float(a[k])+float(b[k])))/normalizer).hex(),'Native binary64 and NumPy add/negate/divide bytes identical')
                        sums.append(dict(coordinate=k,exact_source_sum=str(F(float(a[k]))+F(float(b[k]))),rounded_sum_exact=str(F(float(h[k]))),remainder_exact=str(F(float(low[k]))),rounded_direction_hex=float(d[k]).hex()))
                for j,(left,right) in enumerate(((a,d),(b,d),(h,d),(low,d),(d,d),(h,h),(h,low))):
                    expansion,allowance,unused=dot(left,right,validate=chunks==0);terms[j].extend(expansion);bounds[j].append(allowance)
                coords+=n;chunks+=1
                if prefix_only:break
            if prefix_only:break
        if not prefix_only:
            require(coords==156042224 and len(layout)==552 and all(not f.read(1) for f in files),'Both complete source maps and EOFs')
            for row,sha,nh in zip(rows,hashes,named):require(sha.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==row['named_digest'],'Both full raw and named source hashes')
        for row,f in zip(rows,files):require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'],'Original handles and paths remain stable')
    finally:
        for f in files:f.close()
    products=[math.fsum(v) for v in terms];allowances=[math.nextafter(math.fsum(v)+2*math.ulp(p),math.inf) for v,p in zip(bounds,products)]
    residual=F(products[0])+F(products[1])-F(products[2])-F(products[3]);limit=sum(map(F,allowances[:4]),F(0))
    require(abs(residual)<=limit,'Shared adjoint includes exact source-add rounding remainder')
    total=math.fsum(products[:2]);total_allowance=math.nextafter(math.fsum(allowances[:2])+2*math.ulp(total),math.inf)
    if not prefix_only:require(total+total_allowance<0 and abs(products[4]-1)<1e-10,'Actual combined self reference resolved negative and actual rounded unit norm near1')
    return dict(status='PREFIX_ONLY_SHARED_GRADIENT_ARITHMETIC' if prefix_only else 'COMPLETE_FULL_SHARED_GRADIENT_REFERENCE',
        source_gradient_bindings=[r['binding'] for r in rows],source_gradient_named_digests=[r['named_digest'] for r in rows],
        case_adjoints=products[:2],case_arithmetic_allowances=allowances[:2],self_adjoint=total,self_arithmetic_allowance=total_allowance,
        rounded_sum_adjoint=products[2],source_add_remainder_adjoint=products[3],source_add_adjoint_identity_residual_exact=str(residual),
        rounded_direction_squared_norm=products[4],norm_arithmetic_allowance=allowances[4],rounded_source_sum_squared_norm=products[5],source_sum_norm_arithmetic_allowance=allowances[5],
        rounded_sum_dot_add_remainder=products[6],products=products,arithmetic_allowances=allowances,normalizer=normalizer,direction_sign=-1,
        rounded_direction_named_digest=unit.hexdigest(),coordinates=coords,bytes_read=coords*16,prefix_only=prefix_only,
        full_raw_SHA_and_named_verified=not prefix_only,original_handle_closed=all(f.closed for f in files),exact_coordinate_checks=samples,exact_sum_and_rounding_checks=sums,
        new_direction_file_exports=0,new_parameter_points=0,new_model_or_AD_calls=0)


def materialize(*,root,np,torch,device,rows,layout,reference,budget,require,identity,plain):
    require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['source_gradient_bindings']==[r['binding'] for r in rows]
        and reference['source_gradient_named_digests']==[r['named_digest'] for r in rows],'Only full owned two-map reference admits materialization')
    files=[];hashes=[hashlib.sha256(),hashlib.sha256()];named=[hashlib.sha256(),hashlib.sha256()];unit=hashlib.sha256();state={};coords=0;norms=[]
    try:
        for row in rows:
            require(identity(plain(root/row['binding']['path']))==row['identity'],'Both original source paths before materialization')
            f=(root/row['binding']['path']).open('rb',buffering=0);files.append(f)
            require(identity(os.fstat(f.fileno()))==row['identity'],'Both original source handles')
        for item in layout:
            budget();require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Same552 shared parameter topology')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+[unit]:h.update(header)
            target=torch.empty(tuple(item['shape']),dtype=torch.float64,device=device);flat=target.reshape(-1)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);values=[]
                for f,h,nh in zip(files,hashes,named):
                    raw=np.fromfile(f,dtype='<f8',count=n);require(raw.size==n and np.isfinite(raw).all(),'Complete finite ordered source slice')
                    data=memoryview(raw).cast('B');h.update(data);nh.update(data);values.append(raw)
                d=rounded_direction(values[0],values[1],reference['normalizer']);require(np.isfinite(d).all(),'Rounded shared temporary tangent finite')
                unit.update(memoryview(d).cast('B'));norms.append(float(np.sum(d*d)));flat[start:start+n].copy_(torch.from_numpy(d).to(device));coords+=n
            state[item['name']]=target
        require(coords==156042224 and len(state)==552 and all(not f.read(1) for f in files),'One complete shared temporary tangent and both EOFs')
        for row,f,sha,nh in zip(rows,files,hashes,named):
            require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity']
                and sha.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==row['named_digest'],'Each original source hash/name/identity preserved')
    finally:
        for f in files:f.close()
    require(unit.hexdigest()==reference['rounded_direction_named_digest'] and abs(math.fsum(norms)-reference['rounded_direction_squared_norm'])<1e-10,'Actual temporary direction matches full reference bytes and unit norm')
    return state,dict(status='COMPLETE_TEMPORARY_NEGATIVE_SHARED_GRADIENT_TANGENT',direction_sign=-1,
        source_gradient_bindings=[r['binding'] for r in rows],source_gradient_named_digests=[r['named_digest'] for r in rows],
        normalizer=reference['normalizer'],rounded_direction_named_digest=unit.hexdigest(),full_SHA_verified=True,original_handle_closed=all(f.closed for f in files),
        coordinates=coords,named_parameters=552,new_direction_file_exports=0,new_parameter_points=0)


def review_native4(*,np,captured,q_arrays,seed,packet,response,reference,numeric,require,case_index):
    label=('Scott','Wayne')[case_index];q=q_arrays[label+'_cotangent'];qa=q_arrays[label+'_independent_cotangent'];native=q_arrays[label+'_independent_native_cotangents'];v=captured['tangent_committed']
    require(q.shape==qa.shape==v.shape==(1,60,192) and native.shape==(2,1,60,192) and response['case_id']==seed['cases'][case_index]['case_id'],'Own actual native2 output topology and case')
    require(captured['primal_committed'].dtype==q_arrays[label+'_original_anchor_committed'].dtype
        and captured['primal_committed'].tobytes()==q_arrays[label+'_original_anchor_committed'].tobytes(),'Own actual seed at identical current output')
    def exact(a,b):return sum((F(float(x))*F(float(y)) for x,y in zip(a.ravel(),b.ravel())),F(0))
    actual=exact(q,v);independent=exact(qa,v);expected=F(reference['case_adjoints'][case_index])
    limit=numeric['self_adjoint_abs']+numeric['self_adjoint_rel']*abs(float(expected))+reference['case_arithmetic_allowances'][case_index]
    require(float(abs(actual-expected))<=limit,'Own full parameter reference versus current q dot JVP')
    rows={r['metric']:r for r in response['native_rows']};terms=[];weighted=F(0);weighted_limit=0.
    for i,term in enumerate(packet['primitive_terms']):
        row=rows[term['key']];pair=exact(native[i],v);allow=numeric['self_adjoint_abs']+numeric['self_adjoint_rel']*abs(float(pair))
        require(row['value']==term['actual_native_value'] and row['cap']==term['native_cap'] and float(abs(pair-F(row['plus_derivative'])))<=allow
            and float(abs(-pair-F(row['minus_derivative'])))<=allow,'Each own original native value/cap and both signed independent cotangent pairings')
        coefficient=term['actual_signed_Float64_scalar_coefficient'];weighted+=F(coefficient)*F(row['plus_derivative']);weighted_limit+=abs(coefficient)*allow
        terms.append(dict(metric=term['key'],native_derivative=row['plus_derivative'],independent_cotangent_exact_product=str(pair),numeric_limit=allow))
    q_allow=math.fsum((1e-10+1e-8*abs(float(a)))*abs(float(b)) for a,b in zip(qa.ravel(),v.ravel()))
    require(float(abs(actual-independent))<=q_allow and float(abs(actual-weighted))<=weighted_limit+q_allow,'Actual q, independent q and frozen weighted native2 agree')
    return dict(status='PASS_CURRENT_CASE_NATIVE4_AND_STABLE_PARAMETER_ADJOINT',case_id=response['case_id'],case_index=case_index,
        actual_q_dot_JVP_exact=str(actual),actual_q_dot_JVP=float(actual),stable_case_parameter_reference=float(expected),self_error=float(abs(actual-expected)),self_numeric_limit=limit,
        independent_q_dot_JVP_exact=str(independent),weighted_native_response_exact=str(weighted),native4_rows=terms,weighted_native_numeric_limit=weighted_limit,
        output_seed_pairing_limit=q_allow,seed_binding=seed['array_binding'],true_network_derivative_error_not_certified=True,individual_native_improvements_not_implied_by_sum=True,finite_feasibility_unknown=True)
