"""Full two-old-map reference for a one-map negative direction; no import work."""
import hashlib,math,os
from fractions import Fraction as F
from assets.shared_gradient_reference_e560_v1 import review_native4


def rounded_direction(first,normalizer):return -first/normalizer


def stream_reference(*,root,np,rows,layout,normalizer,budget,require,identity,plain,prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows)==2 and normalizer>0 and math.isfinite(normalizer),'Scott candidate source then Wayne reference only')
    files=[];hashes=[hashlib.sha256(),hashlib.sha256()];named=[hashlib.sha256(),hashlib.sha256()];unit=hashlib.sha256()
    samples=[];division=[];dot=create_expanded_dot(np,samples);terms=[[] for _ in range(6)];bounds=[[] for _ in range(6)];coords=chunks=0
    try:
        for row in rows:
            require(identity(plain(root/row['binding']['path']))==row['identity'],'Original complete reference source path')
            f=(root/row['binding']['path']).open('rb',buffering=0);files.append(f)
            require(identity(os.fstat(f.fileno()))==row['identity'],'Original opened map identity')
        for item in layout:
            require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Canonical named parameter layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+[unit]:h.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);values=[]
                for f,h,nh in zip(files,hashes,named):
                    raw=np.fromfile(f,dtype='<f8',count=n);require(raw.size==n and np.isfinite(raw).all() and np.max(np.abs(raw),initial=0.)<1e100,'Complete finite reference slice')
                    data=memoryview(raw).cast('B');h.update(data);nh.update(data);values.append(raw)
                a,b=values;d=rounded_direction(a,normalizer);require(np.isfinite(d).all(),'Finite Scott-only negative divide');unit.update(memoryview(d).cast('B'))
                if chunks==0:
                    for k in range(0,n,max(1,n//256)):
                        require(float(d[k]).hex()==((-float(a[k]))/normalizer).hex(),'NumPy and native binary64 divide bytes')
                        exact=-F(float(a[k]))/F(normalizer);seen=float(d[k]);previous=math.nextafter(seen,-math.inf);following=math.nextafter(seen,math.inf)
                        require((F(previous)+F(seen))/2<=exact<=(F(seen)+F(following))/2,'Independent exact division midpoint enclosure')
                        division.append(dict(coordinate=k,source_hex=float(a[k]).hex(),direction_hex=seen.hex(),exact_division=str(exact)))
                for j,(left,right) in enumerate(((a,d),(b,d),(a,a),(b,b),(a,b),(d,d))):
                    expansion,allowance,unused=dot(left,right,validate=chunks==0);terms[j].extend(expansion);bounds[j].append(allowance)
                coords+=n;chunks+=1
                if prefix_only:break
            if prefix_only:break
        if not prefix_only:
            require(coords==156042224 and len(layout)==552 and all(not f.read(1) for f in files),'Both complete map EOFs')
            for row,sha,nh in zip(rows,hashes,named):require(sha.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==row['named_digest'],'Both original full raw/name SHA')
        for row,f in zip(rows,files):require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'],'Original handle/path stable through scan')
    finally:
        for f in files:f.close()
    products=[math.fsum(v) for v in terms];allow=[math.nextafter(math.fsum(b)+2*math.ulp(v),math.inf) for b,v in zip(bounds,products)]
    total=math.fsum(products[:2]);total_allow=math.nextafter(math.fsum(allow[:2])+2*math.ulp(total),math.inf)
    if not prefix_only:require(products[0]+allow[0]<0 and abs(products[5]-1)<1e-10,'Actual Scott self negative and rounded norm near1')
    return dict(status='PREFIX_ONLY_RETAINED_SCOTT_ARITHMETIC' if prefix_only else 'COMPLETE_FULL_RETAINED_SCOTT_REFERENCE',
        source_gradient_bindings=[r['binding'] for r in rows],source_gradient_named_digests=[r['named_digest'] for r in rows],
        direction_source_bindings=[rows[0]['binding']],direction_source_named_digests=[rows[0]['named_digest']],case_adjoints=products[:2],case_arithmetic_allowances=allow[:2],
        self_adjoint=total,self_arithmetic_allowance=total_allow,Scott_self_adjoint=products[0],
        source_squared_norms=products[2:4],source_norm_arithmetic_allowances=allow[2:4],source_cross=products[4],source_cross_arithmetic_allowance=allow[4],
        rounded_direction_squared_norm=products[5],norm_arithmetic_allowance=allow[5],products=products,arithmetic_allowances=allow,normalizer=normalizer,direction_sign=-1,
        rounded_direction_named_digest=unit.hexdigest(),coordinates=coords,bytes_read=coords*16,prefix_only=prefix_only,full_raw_SHA_and_named_verified=not prefix_only,
        original_handle_closed=all(f.closed for f in files),exact_coordinate_checks=samples,exact_division_checks=division,new_direction_file_exports=0,new_parameter_points=0,new_model_or_AD_calls=0)


def materialize(*,root,np,torch,device,rows,layout,reference,budget,require,identity,plain):
    from assets.current_gradient_reference_e550_v1 import materialize as one_map
    require(len(rows)==1 and reference['direction_source_bindings']==[rows[0]['binding']]
        and reference['direction_source_named_digests']==[rows[0]['named_digest']],'Only retained Scott materialization source')
    single=dict(reference,source_gradient_binding=rows[0]['binding'],source_gradient_named_digest=rows[0]['named_digest'])
    state,receipt=one_map(root=root,np=np,torch=torch,device=device,row=rows[0],layout=layout,reference=single,budget=budget,require=require,identity=identity,plain=plain)
    receipt.update(source_gradient_bindings=[rows[0]['binding']],source_gradient_named_digests=[rows[0]['named_digest']],paired_Wayne_map_read=False)
    return state,receipt


def review_mixed5(*,np,captured,q_arrays,seed,packet,response,bank,numeric,proof,require,budget,case_index):
    from scipy.spatial.transform import Rotation
    from assets.mixed_output_geometry_e565_v1 import analytic_adjoint
    label=('Scott','Wayne')[case_index];q=q_arrays[label+'_cotangent'];qa=q_arrays[label+'_independent_cotangent'];v=captured['tangent_committed'];y=captured['primal_committed']
    need=require
    need(response['case_id']==seed['cases'][case_index]['case_id']==packet['case_id'] and q.shape==qa.shape==v.shape==y.shape==(1,60,192),'Own original mixed5 case topology')
    anchor=q_arrays[label+'_original_anchor_committed'];need(anchor.dtype==y.dtype and anchor.tobytes()==y.tobytes(),'Admitted mixed5 seed at byte-identical own E521 output')
    context={r['metric']:r for r in response['current_branch_context']['native_guard_rows']}
    analytic=analytic_adjoint(np,Rotation,y,bank['gt_normalized'][0,:60][None].astype(np.float64),bank,packet,context,budget,need)
    need(analytic['composite_cotangent'].tobytes()==qa.tobytes() and analytic['primitive_cotangents'].tobytes()==q_arrays[label+'_independent_primitive_cotangents'].tobytes(),'Fresh independent analytic full mixed5 cotangents match admitted array bytes')
    exact=lambda a,b:sum((F(float(x))*F(float(z)) for x,z in zip(a.ravel(),b.ravel())),F(0))
    actual=exact(q,v);independent=exact(qa,v);weighted=F(0);proof_projection=F(0);rounded_projection=F(0);weighted_limit=0.;proof_limit=0.;rows=[]
    native={r['metric']:r for r in response['native_rows']};physical={r['key']:r for r in response['primitive_rows']}
    for i,term in enumerate(packet['primitive_terms']):
        budget();source=(native if term['kind']=='native' else physical)[term['key']];want=F(source['plus_derivative']);pair=exact(analytic['primitive_cotangents'][i],v)
        limit=numeric['primitive_slope_abs']+numeric['primitive_slope_rel']*abs(float(pair))
        value_limit=numeric['value_abs']+numeric['value_rel']*abs(term['actual_value'])
        need(abs(float(analytic['primitive_values'][i])-term['actual_value'])<=value_limit and source['value']==term['actual_value']
            and float(abs(pair-want))<=limit and float(abs(-pair-F(source['minus_derivative'])))<=limit,'Own original primitive value and signed derivative')
        if term['kind']=='native':need(source['cap']==term['reference_cap'],'Original native cap')
        coefficient=F(term['coefficient_binary_exact']);weight=F(proof['proof_weights_exact'][term['support_index']]);orientation=term['scalar_orientation'];slack=-orientation*want
        need(coefficient==orientation*F(float(weight)),'Original rounded signed coefficient')
        weighted+=coefficient*want;proof_projection+=weight*slack;rounded_projection+=F(float(weight))*slack
        weighted_limit+=abs(float(coefficient))*limit;proof_limit+=float(weight)*limit
        rows.append(dict(support_index=term['support_index'],kind=term['kind'],key=term['key'],primitive_plus_exact=str(want),slack_plus_exact=str(slack),
            exact_positive_proof_weight=str(weight),signed_Float64_coefficient_exact=str(coefficient),independent_primitive_product_exact=str(pair),numeric_limit=limit))
    q_allow=math.fsum((numeric['normal_coordinate_abs']+numeric['normal_coordinate_rel']*abs(float(x)))*abs(float(z)) for x,z in zip(qa.ravel(),v.ravel()))
    total_limit=weighted_limit+q_allow
    need(float(abs(actual-independent))<=q_allow and float(abs(actual-weighted))<=total_limit and weighted==-rounded_projection,'Actual/analytic mixed q and signed rounded proof projection agree')
    return dict(status='PASS_CASE_MIXED5_OUTPUT_RESPONSE_NOT_PARAMETER_ADJOINT',case_id=response['case_id'],case_index=case_index,
        actual_q_dot_JVP_exact=str(actual),independent_q_dot_JVP_exact=str(independent),weighted_primitive_response_exact=str(weighted),
        exact_proof_projection=str(proof_projection),rounded_proof_projection=str(rounded_projection),proof_rounding_residual_exact=str(proof_projection-rounded_projection),
        inherited_primitive_limit=weighted_limit,output_coordinate_pairing_limit=q_allow,total_agreement_limit=total_limit,exact_proof_agreement_limit=proof_limit,
        primitive_rows=rows,new_mixed_parameter_reference_exists=False,true_network_derivative_error_not_certified=True,finite_quality_improvement_unknown=True)


def combine_mixed5(rows,require):
    require(len(rows)==2 and [r['case_index'] for r in rows]==[0,1] and all(r['status']=='PASS_CASE_MIXED5_OUTPUT_RESPONSE_NOT_PARAMETER_ADJOINT' for r in rows),'Both mixed5 responses independently complete')
    total=sum((F(r['actual_q_dot_JVP_exact']) for r in rows),F(0));exact=sum((F(r['exact_proof_projection']) for r in rows),F(0));rounded=sum((F(r['rounded_proof_projection']) for r in rows),F(0))
    limit=math.fsum(r['total_agreement_limit'] for r in rows);plimit=math.fsum(r['exact_proof_agreement_limit'] for r in rows)
    require(float(abs(total+rounded))<=limit,'Combined actual mixed5 output product and rounded proof projection')
    return dict(status='COMPLETE_TWO_CASE_MIXED5_INFORMATION_RESPONSE',actual_joint_q_dot_JVP_exact=str(total),exact_proof_projection=str(exact),rounded_proof_projection=str(rounded),
        exact_minus_rounded_projection=str(exact-rounded),joint_agreement_limit=limit,exact_proof_agreement_limit=plimit,
        output_response_exceeds_original_agreement_scale=abs(total)>F(limit),exact_projection_exceeds_original_agreement_scale=abs(exact)>F(plimit),
        original_agreement_scales_are_not_true_network_error_bounds=True,new_parameter_gradient_computed=False,finite_quality_improvement_unknown=True)


def independent_mixed5_readback(*,raw,seed_arrays,packet,detail,proof,numeric,require,case_index):
    """Fresh standard-library archive reductions; never trusts worker totals."""
    label=('Scott','Wayne')[case_index];v=raw['tangent_committed'][1];q=seed_arrays[label+'_cotangent'][1];qa=seed_arrays[label+'_independent_cotangent'][1]
    primitives=seed_arrays[label+'_independent_primitive_cotangents'][1];seen=detail['current_mixed5_response'];size=11520
    require(len(v)==len(q)==len(qa)==size and len(primitives)==len(packet['primitive_terms'])*size,'Independent full mixed5 topology')
    require(raw['primal_committed'][1].tobytes()==seed_arrays[label+'_original_anchor_committed'][1].tobytes(),'Independent own mixed5 primal bytes')
    exact=lambda x,y:sum((F(float(a))*F(float(b)) for a,b in zip(x,y)),F(0))
    actual=exact(q,v);independent=exact(qa,v);weighted=F(0);ep=F(0);rp=F(0);wl=pl=0.
    rows={r['metric']:r for r in detail['native_rows']};phys={r['key']:r for r in detail['primitive_rows']}
    for i,term in enumerate(packet['primitive_terms']):
        source=(rows if term['kind']=='native' else phys)[term['key']];p=exact(primitives[i*size:(i+1)*size],v);want=F(source['plus_derivative'])
        limit=numeric['primitive_slope_abs']+numeric['primitive_slope_rel']*abs(float(p));weight=F(proof['proof_weights_exact'][term['support_index']]);coef=F(term['coefficient_binary_exact']);slack=-term['scalar_orientation']*want
        require(float(abs(p-want))<=limit and float(abs(-p-F(source['minus_derivative'])))<=limit,'Independent every mixed primitive signed pair')
        weighted+=coef*want;ep+=weight*slack;rp+=F(float(weight))*slack;wl+=abs(float(coef))*limit;pl+=float(weight)*limit
        require(seen['primitive_rows'][i]['independent_primitive_product_exact']==str(p),'Independent primitive exact stored product')
    qlimit=math.fsum((numeric['normal_coordinate_abs']+numeric['normal_coordinate_rel']*abs(float(a)))*abs(float(b)) for a,b in zip(qa,v))
    require(seen['actual_q_dot_JVP_exact']==str(actual) and seen['independent_q_dot_JVP_exact']==str(independent)
        and seen['weighted_primitive_response_exact']==str(weighted) and seen['exact_proof_projection']==str(ep) and seen['rounded_proof_projection']==str(rp)
        and seen['proof_rounding_residual_exact']==str(ep-rp) and seen['total_agreement_limit']==wl+qlimit and seen['exact_proof_agreement_limit']==pl
        and weighted==-rp and float(abs(actual-independent))<=qlimit and float(abs(actual-weighted))<=wl+qlimit,'Independent original mixed5 products, proof and inherited budgets')
    return dict(case_id=detail['case_id'],case_index=case_index,actual_q_dot_JVP_exact=str(actual),exact_proof_projection=str(ep),rounded_proof_projection=str(rp),independent_full_raw_readback=True)
