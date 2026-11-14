# coding: utf-8
"""Genuine physical23-term scalar; reuse19 verified primitive adjoints."""
from assets import composite_output_geometry_e412_v1 as original


def torch_scalar(torch,y,truth,bank,packet,native,budget):
    nonraw = [term for term in packet['primitive_terms'] if term['family'] != 'raw_face']
    scalar,values = original.torch_scalar(torch,y,truth,bank,dict(packet,primitive_terms=nonraw),native,budget)
    ordered,raw_weighted,cursor = [],[],0
    for term in packet['primitive_terms']:
        if term['family'] == 'raw_face':
            line = term['physical_primitive_lineage']
            f,k = line['frame'],line['channel_index']
            if f*192+141+k != line['normalized_output_index']:
                raise ValueError('Original flattened raw-expression coordinate')
            if float(bank['face_std'][k]) != line['raw_expression_scale'] or float(bank['face_mean'][k]) != line['raw_expression_mean']:
                raise ValueError('Original physical raw-expression mean/std')
            value = y[0,f,141+k]*float(bank['face_std'][k])+float(bank['face_mean'][k])
            ordered.append(value)
            raw_weighted.append(value*term['actual_signed_Float64_scalar_coefficient'])
        else:
            ordered.append(values[cursor])
            cursor += 1
    return scalar+torch.stack(raw_weighted).sum(),torch.stack(ordered)


def load_cache(np,anchor,packet,plan,root,read,budget,need):
    entries,pi_gaps = {},[]
    for j in range(2):
        budget()
        old_packet = read(plan['inputs']['cache_packet%d'%j]['binding']['path'])
        old_review = read(plan['inputs']['cache_review%d'%j]['binding']['path'])
        with np.load(root/plan['inputs']['cache_seed%d'%j]['binding']['path'],allow_pickle=False) as z:
            need(z['original_anchor_committed'].dtype == anchor.dtype
                 and z['original_anchor_committed'].tobytes() == anchor.tobytes(),'Original exact cache anchor')
            values,gradients = z['independent_primitive_values'].copy(),z['independent_primitive_cotangents'].copy()
        need(gradients.shape == (len(old_packet['primitive_terms']),1,60,192),'Original complete independent primitive-cache shape')
        pi_gaps.append(old_review['minimum_independent_principal_log_pi_gap'])
        for i,term in enumerate(old_packet['primitive_terms']):
            key = term['primitive_index']
            entry = dict(key=term['key'],family=term['family'],value=float(values[i]),q=gradients[i].copy(),
                cache_seed_binding=plan['inputs']['cache_seed%d'%j]['binding'],cache_term_index=i)
            if key in entries:
                prior = entries[key]
                need(prior['key'] == entry['key'] and prior['family'] == entry['family'],'Duplicate primitive-cache identity')
                limits = plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*np.abs(prior['q'])
                need(np.all(np.abs(prior['q']-entry['q']) <= limits),'Two historical independent caches agree at original limits')
            else:
                entries[key] = entry
    selected = {}
    for term in packet['primitive_terms']:
        key = term['primitive_index']
        if key in entries:
            entry = entries[key]
            need(entry['key'] == term['key'] and entry['family'] == term['family'],'Cache identity matches this physical primitive')
            selected[key] = entry
    need(len(selected) == 19,'Exactly19 genuine primitive adjoints reused')
    return dict(entries=selected,minimum_pi_gap=min(pi_gaps))


def analytic_adjoint(np,Rotation,y,truth,bank,packet,native,budget,need,*,cache):
    fresh_terms = [term for term in packet['primitive_terms']
                   if term['primitive_index'] not in cache['entries'] and term['family'] != 'raw_face']
    need(len(fresh_terms) == 3 and all(term['family'] == 'amplitude_energy' for term in fresh_terms),
         'Only the actual three uncached physical energy adjoints')
    fresh = original.analytic_adjoint(np,Rotation,y,truth,bank,dict(packet,primitive_terms=fresh_terms),native,budget,need)
    fresh_rows = {term['primitive_index']:i for i,term in enumerate(fresh_terms)}
    gradients,values,origins = [],[],[]
    for term in packet['primitive_terms']:
        budget()
        index = term['primitive_index']
        if index in cache['entries']:
            entry = cache['entries'][index]
            q,value = entry['q'].copy(),entry['value']
            origin = dict(kind='verified_historical_cache',binding=entry['cache_seed_binding'],term_index=entry['cache_term_index'])
        elif term['family'] == 'raw_face':
            line = term['physical_primitive_lineage']
            f,k = line['frame'],line['channel_index']
            need(f*192+141+k == line['normalized_output_index']
                 and float(bank['face_std'][k]) == line['raw_expression_scale']
                 and float(bank['face_mean'][k]) == line['raw_expression_mean'],'Independent original raw-coordinate lineage')
            q = np.zeros((1,60,192),dtype=np.float64)
            q[0,f,141+k] = float(bank['face_std'][k])
            value = float(y[0,f,141+k]*float(bank['face_std'][k])+float(bank['face_mean'][k]))
            origin = dict(kind='independent_raw_coordinate',flat_index=line['normalized_output_index'])
        else:
            i = fresh_rows[index]
            q,value = fresh['primitive_cotangents'][i].copy(),float(fresh['primitive_values'][i])
            origin = dict(kind='independent_uncached_energy',primitive_index=index)
        need(q.shape == (1,60,192) and np.isfinite(q).all(),'Complete finite independent physical primitive adjoint')
        gradients.append(q)
        values.append(value)
        origins.append(origin)
    terms = np.stack(gradients)
    coefficients = np.asarray([term['actual_signed_Float64_scalar_coefficient'] for term in packet['primitive_terms']],dtype=np.float64)
    return dict(primitive_cotangents=terms,composite_cotangent=np.sum(terms*coefficients[:,None,None,None],axis=0),
        primitive_values=np.asarray(values),scalar=float(np.dot(coefficients,np.asarray(values))),
        minimum_principal_log_pi_gap=min(cache['minimum_pi_gap'],fresh['minimum_principal_log_pi_gap']),
        primitive_origins=origins,cached_primitive_count=19,uncached_energy_count=3,raw_coordinate_count=1)
