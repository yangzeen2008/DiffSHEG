"""Stream one new covector and the two unchanged actual current directions."""
import hashlib, math, os
from fractions import Fraction as F


def stream(*, root, np, rows, layout, directions, budget, require, identity, plain, prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows)==3 and len(directions)==2, 'One map and exactly two original raw covectors')
    files=[]; hashes=[hashlib.sha256() for _ in rows]; named=[hashlib.sha256() for _ in rows]
    normalized=[hashlib.sha256(),hashlib.sha256()]; terms=[[],[],[]]; bounds=[[],[],[]]; absolute=[[],[],[]]
    samples=[]; dot=create_expanded_dot(np,samples); coords=0; chunks=0; branches={}
    try:
        for row in rows:
            require(identity(plain(root/row['binding']['path']))==row['identity'], 'Original input map path identity')
            f=(root/row['binding']['path']).open('rb',buffering=0); files.append(f)
            require(identity(os.fstat(f.fileno()))==row['identity'], 'Original opened map identity')
        for item in layout:
            require(item['offset']==coords and math.prod(item['shape'])==item['count'], 'Original552 tensor layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+normalized: h.update(header)
            for start in range(0,item['count'],262144):
                budget(); n=min(262144,item['count']-start); values=[]
                for f,h,nh in zip(files,hashes,named):
                    v=np.fromfile(f,dtype='<f8',count=n)
                    require(v.size==n and np.isfinite(v).all() and np.max(np.abs(v),initial=0.)<1e100, 'Finite bounded complete binary64 map slice')
                    raw=memoryview(v).cast('B'); h.update(raw); nh.update(raw); values.append(v)
                g=values[0]; vectors=[]
                for j,d in enumerate(directions):
                    require(d['direction_sign']==1 and d['raw_normalizer']>0, 'Original positive0/1 normalization order')
                    v=values[j+1]/d['raw_normalizer']; normalized[j].update(memoryview(v).cast('B')); vectors.append(v)
                for j,v in enumerate(vectors+[g]):
                    e,b,a=dot(g,v,validate=(chunks==0)); terms[j].extend(e); bounds[j].append(b); absolute[j].append(a)
                    if j==2: branches.setdefault(item['name'].split('.')[0],[]).extend(e)
                coords+=n; chunks+=1
                if prefix_only: break
            if prefix_only: break
        if not prefix_only:
            require(coords==156042224 and len(layout)==552 and all(not f.read(1) for f in files), 'All original coordinates and three exact EOFs')
            for row,h,nh in zip(rows,hashes,named):
                require(h.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==row['named_digest'], 'Full map SHA and name/shape digest')
            require([h.hexdigest() for h in normalized]==[d['direction_normalized_named_digest'] for d in directions], 'Exact original rounded unit directions')
        for row,f in zip(rows,files):
            require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'], 'Original map handle/path stable')
    finally:
        for f in files: f.close()
    products=[math.fsum(t) for t in terms]
    allowances=[math.nextafter(math.fsum(b)+2*math.ulp(v),math.inf) for b,v in zip(bounds,products)]
    return dict(products=products,arithmetic_allowances=allowances,absolute_product_sums=[math.fsum(a) for a in absolute],
        branch_squared_norms={n:math.fsum(v) for n,v in branches.items()},coordinates=coords,bytes_read=coords*24,
        full_SHAs_verified=not prefix_only,prefix_only=prefix_only,original_handles_closed=all(f.closed for f in files),exact_coordinate_checks=samples)


def compare(result, reference, require):
    require(result['full_SHAs_verified'] and not result['prefix_only'] and result['original_handles_closed'], 'Only full map review may admit')
    pairs=[]
    for j,row in enumerate(reference['two_stable_composite_references']):
        expected=F(row['serialized_cotangent_exact_binary_product']); actual=result['products'][j]
        error=float(abs(F(actual)-expected)); limit=row['inherited_numeric_budget']+result['arithmetic_allowances'][j]
        require(row['direction_index']==j and error<=limit, 'Current q dot JVP versus full parameter VJP adjoint')
        pairs.append(dict(direction_index=j,exact_serialized_output_reference=str(expected),parameter_dot=actual,error=error,numeric_limit=limit))
    require(result['products'][2]>=0, 'Nonnegative actual gradient squared norm')
    return dict(adjoint_pairs=pairs,gradient_squared_norm=result['products'][2],gradient_nonzero=result['products'][2]>0,
        numerical_agreement_not_true_derivative_error_certificate=True,new_parameter_direction_created=False,
        finite_step_or_full_space_feasibility='UNKNOWN',training_admitted=False)
