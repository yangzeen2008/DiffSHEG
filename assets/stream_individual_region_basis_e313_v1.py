"""Read complete immutable parameter basis files for virtual individual rows.

There are no parameter solutions, model calls or synthetic module callbacks.
Missing required basis files refuse full42 iteration before file streaming.
"""
import hashlib
from assets.individual_region_basis_e313_v1 import coefficient_matrices
COUNT=156042224
def inspect_inventory(spec,bindings):
    labels=set(spec['basis_order']);unknown=set(bindings)-labels
    if unknown:raise ValueError('Unknown or aliased parameter basis roles')
    missing=[label for label in spec['basis_order'] if label not in bindings]
    for label,item in bindings.items():
        if item['binding']['bytes']!=8*COUNT or not item.get('named_digest'):
            raise ValueError('Each actual file requires complete Float64 coordinate bytes and named digest')
    return dict(ready=not missing,available=len(bindings),required=42,missing=missing)
def iter_complete_basis(root,spec,bindings,layout,check,np,verify_binding):
    inventory=inspect_inventory(spec,bindings)
    if not inventory['ready']:raise ValueError('Complete parameter basis missing: '+','.join(inventory['missing']))
    if len(layout)!=552 or sum(x['count'] for x in layout)!=COUNT:
        raise ValueError('Original complete named parameter layout required')
    labels=spec['basis_order'];hashes=[hashlib.sha256() for _ in labels]
    for label in labels:check();verify_binding(bindings[label]['binding'])
    handles=[(root/bindings[label]['binding']['path']).open('rb') for label in labels]
    try:
        for item in layout:
            check()
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                check();count=min(65536,item['count']-offset)
                values=np.stack([np.fromfile(f,dtype=np.float64,count=count) for f in handles])
                if values.shape!=(42,count) or not np.isfinite(values).all():raise ValueError('All real full coordinate blocks required')
                for h,v in zip(hashes,values):h.update(memoryview(v).cast('B'))
                yield item,offset,values
        if any(f.read(1)!=b'' for f in handles):raise ValueError('Complete basis files exact EOF')
        for h,label in zip(hashes,labels):
            if h.hexdigest()!=bindings[label]['named_digest']:raise ValueError('Complete names/shapes/coordinate identity differs')
        check()
    finally:
        for f in handles:f.close()
def individual_chunk(spec,values,np):
    if values.ndim!=2 or values.shape[0]!=42 or values.dtype!=np.float64 or not np.isfinite(values).all():
        raise ValueError('Exact actual42-basis Float64 block')
    _,C=coefficient_matrices(spec,np)
    return C@values
