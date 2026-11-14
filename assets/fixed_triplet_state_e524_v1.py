"""Fixed data-independent B1/CFM/E521 states; no import-time tensor work."""
import contextlib,hashlib,os


def construct(*,point,np,torch,params_cpu,B1,catalog,readiness,root,device,budget,require,plan,read):
    if point=='fixed_E521':
        from assets.fixed_E470_affine_correction_e513_v1 import stream_corrected_E470_state
        expected=[read(b['path'])['rounded_normalized_named_digest'] for b in readiness['map_review_bindings']]
        state,receipt=stream_corrected_E470_state(np=np,torch=torch,params_cpu=params_cpu,B1=B1,catalog=catalog,
            readiness=readiness,root=root,device=device,budget=budget,require=require,expected_normalized_digests=expected,
            expected_E470_receipt=read(plan['E470_construction_binding']['path']),scalar_contract=read(plan['correction_coefficient_binding']['path']))
        require(receipt['candidate_parameter_named_digest']==plan['expected_E521_named_digest'],
            'Exactly already-verified E521 parameter bytes, no data-dependent refit')
        return state,receipt
    require(point in ('unmoved_B1','original_CFM_fixed_point'),'Only the two frozen reference states')
    state={name:torch.from_numpy(value).to(device) for name,value in B1.items()}
    row=plan['CFM_delta'];sha=hashlib.sha256();coordinate_count=0
    with contextlib.ExitStack() as stack:
        handle=stack.enter_context((root/row['binding']['path']).open('rb',buffering=0)) if point=='original_CFM_fixed_point' else None
        for item in catalog['named_layout']:
            budget();name=item['name'];source=params_cpu[name]
            require(source.dtype==torch.float64 and tuple(source.shape)==tuple(item['shape']) and item['offset']==coordinate_count,
                'Same original552 Double parameter layout and no parameter mutation')
            if handle is None:state[name]=source.detach().to(device)
            else:
                original=source.detach().contiguous().numpy().reshape(-1);replacement=torch.empty(tuple(source.shape),dtype=torch.float64,device=device)
                for start in range(0,item['count'],262144):
                    budget();count=min(262144,item['count']-start);delta=np.fromfile(handle,dtype='<f8',count=count)
                    require(len(delta)==count and np.isfinite(delta).all(),'Complete original fixed CFM displacement')
                    sha.update(memoryview(delta).cast('B'));value=np.add(original[start:start+count],delta)
                    require(np.isfinite(value).all(),'One original fixed DoubleE9+CFM addition, no scaling')
                    replacement.reshape(-1)[start:start+count].copy_(torch.from_numpy(value).to(device))
                state[name]=replacement
            coordinate_count+=item['count']
        require(coordinate_count==156042224 and len(state)==560,'All552 original parameters and8 fixed B1 buffers')
        if handle is not None:
            require(not handle.read(1) and sha.hexdigest()==row['binding']['sha256'],'Full consumed CFM map SHA and EOF')
            info=os.fstat(handle.fileno())
            require(dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)==row['identity'],
                'Original CFM input handle identity preserved')
    require(handle is None or handle.closed,'Original CFM map handle closed')
    return state,dict(status='ONE_FIXED_ORIGINAL_REFERENCE_STATE_NO_MODEL_OR_QUALITY_ADMISSION',point=point,
        coordinates=coordinate_count,named_parameters=552,original_B1_buffers=8,
        CFM_full_SHA_verified=point=='original_CFM_fixed_point',CFM_map_handle_closed=handle is None or handle.closed,
        original_parameter_values_not_mutated=True,optimizer_updates=0,parameter_maps_exported=0)
