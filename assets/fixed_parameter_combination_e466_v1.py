"""Future single fixed functional parameter point. No work or ML import on import."""
import contextlib,hashlib,math,os

def stream_anchor_state_hash(*,np,torch,params_cpu,B1,catalog,root,budget,require):
    """Original nested_tensor_hash byte convention, no new model/output point.

    Hash sorted state keys. Read anchor slices by the original offsets, combine
    with original DoubleE9 bytes, and compare the result to the historical full
    functional anchor hash before constructing any future candidate.
    """
    items={v['name']:v for v in catalog['named_layout']};require(not set(items)&set(B1),'Parameter/buffer names disjoint')
    h=hashlib.sha256();h.update(b'dict');row=catalog['common_materials']['anchor_delta']
    with (root/row['binding']['path']).open('rb',buffering=0) as f:
        for name in sorted(set(items)|set(B1),key=lambda k:(type(k).__name__,str(k))):
            budget();h.update(repr(('str',name)).encode())
            if name in B1:
                a=B1[name];h.update(str((str(torch.from_numpy(a).dtype),tuple(a.shape))).encode());h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
            else:
                item=items[name];base=params_cpu[name].detach();require(base.device.type=='cpu' and base.dtype==torch.float64,'Original Double CPU anchor base')
                h.update(str(('torch.float64',tuple(item['shape']))).encode());b=base.numpy().reshape(-1);f.seek(item['offset']*8)
                for start in range(0,item['count'],262144):
                    budget();n=min(262144,item['count']-start);delta=np.fromfile(f,dtype='<f8',count=n);require(delta.size==n and np.isfinite(delta).all(),'Complete original anchor slice')
                    a=np.add(b[start:start+n],delta);h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def parameter_named_digest(*,state,layout,budget):
    """Independently read back the actual functional candidate tensor bytes."""
    h=hashlib.sha256()
    for item in layout:
        budget();h.update(item['name'].encode()+str(tuple(item['shape'])).encode());a=state[item['name']].detach().cpu().contiguous().numpy();h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def normalized_chunk(np,value,normalizer,sign,require):
    require(value.dtype==np.float64 and normalizer>0 and sign in (-1,1),'Original Double direction units and sign')
    actual=value/normalizer if sign==1 else -value/normalizer
    require(np.isfinite(actual).all(),'Finite original rounded normalized direction')
    return actual

def stream_fixed_candidate_state(*,np,torch,params_cpu,B1,catalog,readiness,root,device,budget,require,expected_normalized_digests):
    """Construct one temporary functional state after future GPU authorization.

    d_j=Float64(+/- raw_j/normalizer_j), exactly the original JVP convention.
    p_j=Float64(c_j*d_j); increment=Float64(...Float64(p_0+p_1)+...+p_22).
    theta_anchor=Float64(Double_E9+original_anchor_displacement).
    theta_candidate=Float64(theta_anchor+increment); B1 buffers are unchanged.
    Output proxy used fsum of output tangents; this fixed ordered parameter sum
    has different rounding. No equivalence or pure-network-curvature claim is
    made. Only later original native/physical checks can accept the real output.
    This is source preparation only in E465; never export or train here.
    """
    require(readiness['all_full_SHA_and_raw_named_passed'] and readiness['all_original_normalizer_gates_passed'],'Completed original map readiness required before one future point')
    layout=catalog['named_layout'];directions=catalog['directions'];require(len(directions)==23 and len(layout)==552 and list(params_cpu)==[x['name'] for x in layout],'Original552 parameter names and23 fixed coefficients')
    require(len(expected_normalized_digests)==23,'All actual CPU-normalized named direction digests')
    source_rows=[catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in directions]
    raw_hashes=[hashlib.sha256() for _ in source_rows];named_hashes=[hashlib.sha256() for _ in source_rows];direction_hashes=[hashlib.sha256() for _ in directions];candidate_hash=hashlib.sha256();coordinates=0
    state={k:torch.from_numpy(v).to(device) for k,v in B1.items()};require(len(state)==8,'Original8 frozen B1 buffers')
    increment_squared=[];changed=lost=0;maximum_increment=maximum_observed_addition_difference=0.;closed=False
    with contextlib.ExitStack() as stack:
        files=[stack.enter_context((root/r['binding']['path']).open('rb',buffering=0)) for r in source_rows]
        for item in layout:
            budget();name=item['name'];base=params_cpu[name].detach();require(base.device.type=='cpu' and base.dtype==torch.float64 and tuple(base.shape)==tuple(item['shape']) and item['offset']==coordinates,'Original Double CPU E9 tensor layout')
            base_np=base.numpy().reshape(-1);replacement=torch.empty(tuple(item['shape']),dtype=torch.float64,device=device);flat=replacement.reshape(-1);header=name.encode()+str(tuple(item['shape'])).encode()
            for h in named_hashes+direction_hashes+[candidate_hash]:h.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);anchor_delta=np.fromfile(files[0],dtype='<f8',count=n);require(anchor_delta.size==n and np.isfinite(anchor_delta).all(),'Complete original anchor chunk')
                b=memoryview(anchor_delta).cast('B');raw_hashes[0].update(b);named_hashes[0].update(b);increment=np.zeros(n,dtype=np.float64)
                for j,d in enumerate(directions):
                    value=np.fromfile(files[j+1],dtype='<f8',count=n);require(value.size==n and np.isfinite(value).all(),'Complete original raw direction chunk')
                    b=memoryview(value).cast('B');raw_hashes[j+1].update(b);named_hashes[j+1].update(b)
                    actual=normalized_chunk(np,value,d['raw_normalizer'],d['direction_sign'],require);direction_hashes[j].update(memoryview(actual).cast('B'))
                    product=np.multiply(np.float64(d['coefficient']),actual);np.add(increment,product,out=increment)
                theta_anchor=np.add(base_np[start:start+n],anchor_delta);candidate=np.add(theta_anchor,increment)
                require(np.isfinite(candidate).all() and np.isfinite(increment).all(),'One finite fixed candidate, no rescale/repair')
                candidate_hash.update(memoryview(candidate).cast('B'));flat[start:start+n].copy_(torch.from_numpy(candidate).to(device))
                increment_squared.append(float(np.sum(increment*increment)));maximum_increment=max(maximum_increment,float(np.max(np.abs(increment),initial=0.)))
                changed+=int(np.count_nonzero(candidate!=theta_anchor));lost+=int(np.count_nonzero((candidate==theta_anchor)&(increment!=0)))
                # Diagnostic Float64 subtraction also rounds; never an exact
                # error certificate or scientific acceptance allowance.
                diagnostic=np.subtract(np.subtract(candidate,theta_anchor),increment);maximum_observed_addition_difference=max(maximum_observed_addition_difference,float(np.max(np.abs(diagnostic),initial=0.)))
                coordinates+=n
            state[name]=replacement
        require(coordinates==156042224 and all(not f.read(1) for f in files),'All24 complete EOFs and original coordinates')
        for row,f,h in zip(source_rows,files,raw_hashes):
            s=os.fstat(f.fileno());require(dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)==row['identity'] and h.hexdigest()==row['binding']['sha256'],'Actual consumed map SHA and original open handle identity')
        for j,d in enumerate(directions):
            require(named_hashes[j+1].hexdigest()==d['direction_raw_named_digest'],'Actual raw named map identity')
            require(direction_hashes[j].hexdigest()==expected_normalized_digests[j],'Every normalized direction matches completed CPU readiness bytes')
    closed=all(f.closed for f in files)
    return state,dict(status='ONE_FUTURE_TEMPORARY_FIXED_PARAMETER_STATE_CREATED_NO_ADMISSION',coefficient_binding=catalog['candidate_binding'],coordinates=coordinates,named_parameters=552,original_B1_buffers=8,all24_raw_SHAs_verified=True,all23_raw_named_digests_verified=True,all_file_handles_closed=closed,candidate_parameter_named_digest=candidate_hash.hexdigest(),rounded_normalized_direction_named_digests=[h.hexdigest() for h in direction_hashes],increment_squared_norm=math.fsum(increment_squared),maximum_increment_coordinate=maximum_increment,changed_parameter_coordinates=changed,nonzero_increment_lost_in_final_addition_coordinates=lost,maximum_observed_Float64_addition_difference_diagnostic_only=maximum_observed_addition_difference,combination_arithmetic='Original rounded normalized directions; separate Float64 coefficient products; ordered23 Float64 additions; Float64(DoubleE9+anchor_delta) then Float64(anchor+increment)',same_arithmetic_as_output_proxy_fsum=False,real_output_quality_not_yet_evaluated=True,source_model_parameter_updates=0,optimizer_updates=0,new_parameter_points=1,parameter_maps_exported=0)
