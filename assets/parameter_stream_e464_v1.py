# coding: utf-8
"""Bounded original-map integrity reader; no combination, tensor or model export."""
import hashlib,math,os,time

def stream_check(np,row,layout,root,common,budget,*,normalizer=None,sign=None,expected_named=None):
    path=root/row['binding']['path'];common.require(common.identity(common.plain(path))==row['identity'],'Original map identity before open: '+str(path))
    raw_hash=hashlib.sha256();named=hashlib.sha256();normalized_named=hashlib.sha256();raw_parts=[];unit_parts=[];coordinates=0;chunks=0;started=time.monotonic();maximum=0.
    with path.open('rb',buffering=0) as f:
        common.require(common.identity(os.fstat(f.fileno()))==row['identity'],'Original opened map identity')
        for item in layout:
            budget();common.require(item['offset']==coordinates and item['count']==math.prod(item['shape']),'Original complete named layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode();named.update(header);normalized_named.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);v=np.fromfile(f,dtype='<f8',count=n)
                common.require(v.size==n and np.isfinite(v).all(),'Complete finite map chunk: '+str(path))
                raw=memoryview(v).cast('B');raw_hash.update(raw);named.update(raw);raw_parts.append(float(np.sum(v*v)));maximum=max(maximum,float(np.max(np.abs(v),initial=0.)))
                if normalizer is not None:
                    common.require(normalizer>0 and sign in (-1,1),'Frozen original normalizer/sign')
                    d=v/normalizer if sign==1 else -v/normalizer
                    common.require(np.isfinite(d).all(),'Actual normalized Float64 coordinates finite')
                    normalized_named.update(memoryview(d).cast('B'));unit_parts.append(float(np.sum(d*d)))
                coordinates+=n;chunks+=1
        common.require(coordinates==156042224 and len(layout)==552 and not f.read(1),'All original156M coordinates/552 names/EOF')
        common.require(common.identity(os.fstat(f.fileno()))==row['identity'],'Original map handle unchanged')
    common.require(common.identity(common.plain(path))==row['identity'],'Original map path unchanged')
    raw_ok=raw_hash.hexdigest()==row['binding']['sha256'];named_ok=expected_named is None or named.hexdigest()==expected_named
    return dict(binding=row['binding'],identity=row['identity'],coordinates=coordinates,named_tensors=len(layout),chunks=chunks,bytes_read=coordinates*8,raw_sha256=raw_hash.hexdigest(),raw_SHA_passed=raw_ok,raw_named_digest=named.hexdigest(),raw_named_digest_passed=named_ok,expected_raw_named_digest=expected_named,raw_squared_norm=math.fsum(raw_parts),raw_maximum_absolute=maximum,normalized_squared_norm=math.fsum(unit_parts) if normalizer is not None else None,rounded_normalized_named_digest=normalized_named.hexdigest() if normalizer is not None else None,normalizer=normalizer,sign=sign,file_handle_closed=f.closed,seconds=time.monotonic()-started,chunk_coordinates=262144,new_maps_exported=0)
