"""Prepared functional correction from exact audited E470 bytes; no import work.

This module is not called by CPU preparation. The future real case must verify
its fixed coefficient contract and all original readiness/resource conditions.
"""
import contextlib,hashlib,math,os,struct
from assets.fixed_parameter_combination_e466_v1 import (
    normalized_chunk, parameter_named_digest, stream_fixed_candidate_state,
)


def stream_corrected_E470_state(*,np,torch,params_cpu,B1,catalog,readiness,root,
        device,budget,require,expected_normalized_digests,expected_E470_receipt,scalar_contract):
    """One fixed correction, with a separately verified reconstruction of E470.

    Recreate E470 by its original ordered23 construction and verify both the
    complete receipt and actual tensor digest. Then, in the fixed current-column
    order, compute separate Float64(a_j*d_j) products and ordered Float64 sums.
    Final addition is to the E470 bytes, never to altered old E461 coefficients.
    No step search, clipping, rescale, export, checkpoint write or optimizer.
    """
    ids=[6,21,9,20,1,13,2,10,4,22,0,16,3]
    require(scalar_contract['current_existing_direction_indices']==ids
            and scalar_contract['coefficient_format']=='IEEE754_BINARY64_LITTLE_ENDIAN'
            and scalar_contract['serialized_affine_contract_passed'],
            'Fixed thirteen serialized coefficients passed complete CPU affine review')
    coefficients=scalar_contract['serialized_coefficients']
    require(len(coefficients)==13 and all(math.isfinite(x) for x in coefficients)
            and struct.pack('<13d',*coefficients).hex()==scalar_contract['coefficient_bytes_hex'],
            'Exact original scalar serialization bytes before constructing one future point')
    base,base_receipt=stream_fixed_candidate_state(np=np,torch=torch,params_cpu=params_cpu,B1=B1,
        catalog=catalog,readiness=readiness,root=root,device=device,budget=budget,require=require,
        expected_normalized_digests=expected_normalized_digests)
    require(base_receipt==expected_E470_receipt
            and parameter_named_digest(state=base,layout=catalog['named_layout'],budget=budget)
                ==expected_E470_receipt['candidate_parameter_named_digest'],
            'Exact actual E470 tensor bytes verified before adding correction')
    directions=[catalog['directions'][i] for i in ids]
    raw_hashes=[hashlib.sha256() for _ in ids];raw_named=[hashlib.sha256() for _ in ids]
    normalized=[hashlib.sha256() for _ in ids];corrected_hash=hashlib.sha256()
    state={k:base[k] for k in B1};coordinates=0;norm_terms=[];changed=lost=0
    maximum_increment=maximum_addition_difference=0.0
    with contextlib.ExitStack() as stack:
        files=[stack.enter_context((root/d['raw_gradient']['binding']['path']).open('rb',buffering=0)) for d in directions]
        for item in catalog['named_layout']:
            budget();name=item['name'];original=base.pop(name)
            require(original.dtype==torch.float64 and tuple(original.shape)==tuple(item['shape'])
                    and item['offset']==coordinates,'Original audited E470 Double parameter layout')
            original_values=original.detach().cpu().contiguous().numpy().reshape(-1)
            replacement=torch.empty(tuple(item['shape']),dtype=torch.float64,device=device);flat=replacement.reshape(-1)
            header=name.encode()+str(tuple(item['shape'])).encode()
            for h in raw_named+normalized+[corrected_hash]:h.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);increment=np.zeros(n,dtype=np.float64)
                for j,d in enumerate(directions):
                    raw=np.fromfile(files[j],dtype='<f8',count=n)
                    require(raw.size==n and np.isfinite(raw).all(),'Complete original correction direction slice')
                    data=memoryview(raw).cast('B');raw_hashes[j].update(data);raw_named[j].update(data)
                    actual=normalized_chunk(np,raw,d['raw_normalizer'],d['direction_sign'],require)
                    normalized[j].update(memoryview(actual).cast('B'))
                    product=np.multiply(np.float64(coefficients[j]),actual)
                    np.add(increment,product,out=increment)
                origin=original_values[start:start+n];corrected=np.add(origin,increment)
                require(np.isfinite(corrected).all() and np.isfinite(increment).all(),
                        'One fixed finite temporary correction, no adjustment')
                corrected_hash.update(memoryview(corrected).cast('B'))
                flat[start:start+n].copy_(torch.from_numpy(corrected).to(device))
                norm_terms.append(float(np.sum(increment*increment)))
                maximum_increment=max(maximum_increment,float(np.max(np.abs(increment),initial=0.0)))
                changed+=int(np.count_nonzero(corrected!=origin))
                lost+=int(np.count_nonzero((corrected==origin)&(increment!=0)))
                error=np.subtract(np.subtract(corrected,origin),increment)
                maximum_addition_difference=max(maximum_addition_difference,float(np.max(np.abs(error),initial=0.0)))
                coordinates+=n
            state[name]=replacement
        require(coordinates==156042224 and len(state)==560 and all(not f.read(1) for f in files),
                'All thirteen raw EOFs and every original parameter coordinate consumed')
        for j,(d,f) in enumerate(zip(directions,files)):
            row=d['raw_gradient'];s=os.fstat(f.fileno())
            require(dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)==row['identity']
                    and raw_hashes[j].hexdigest()==row['binding']['sha256']
                    and raw_named[j].hexdigest()==d['direction_raw_named_digest']
                    and normalized[j].hexdigest()==expected_normalized_digests[ids[j]],
                    'Every consumed correction map full SHA, named digest and normalized bytes')
    require(all(f.closed for f in files),'All correction map handles closed')
    for name,values in B1.items():
        require(state[name].detach().cpu().contiguous().numpy().tobytes()==values.tobytes(),
                'All eight original B1 buffers unchanged by correction')
    require(parameter_named_digest(state=state,layout=catalog['named_layout'],budget=budget)==corrected_hash.hexdigest(),
            'Actual temporary corrected tensor digest matches generated bytes')
    return state,dict(status='ONE_TEMPORARY_CORRECTION_FROM_AUDITED_E470_NO_QUALITY_ADMISSION',
        base_E470_parameter_named_digest=base_receipt['candidate_parameter_named_digest'],
        candidate_parameter_named_digest=corrected_hash.hexdigest(),coordinates=coordinates,named_parameters=552,
        original_B1_buffers=8,existing_direction_indices=ids,serialized_coefficient_bytes_hex=scalar_contract['coefficient_bytes_hex'],
        all13_raw_SHAs_and_named_and_normalized_digests_verified=True,all_correction_map_handles_closed=True,
        increment_squared_norm=math.fsum(norm_terms),maximum_increment_coordinate=maximum_increment,
        changed_parameter_coordinates=changed,nonzero_increment_lost_in_final_addition_coordinates=lost,
        maximum_observed_Float64_addition_difference_diagnostic_only=maximum_addition_difference,
        arithmetic='Reconstruct and verify original E470 bytes; separate binary64 products in fixed13 order, ordered binary64 sums, one binary64 addition to E470',
        parameter_rounding_error_certified=False,nonlinear_error_certified=False,actual_quality_evaluated=False,
        existing_E470_reconstructions=1,new_unique_parameter_points=1,source_model_parameter_updates=0,
        optimizer_updates=0,parameter_maps_exported=0)
