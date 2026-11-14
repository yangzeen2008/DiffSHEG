"""Chunked native parameter-map review; no Torch, device or model imports."""
import hashlib, math, os

def scalar(np,output,bank,cell):
    t=cell['frame'];ch=cell['channel_index']
    return float(output[0,t,141+ch]*float(bank['face_std'][ch])+float(bank['face_mean'][ch]))

def stream(np,root,inputs,layout,chunk_coordinates,budget,require):
    """Files: raw42, jerk/body/pose, direction, three new maps (49 total)."""
    require(len(inputs)==49,'Exactly49 full native input files')
    files=[];hashes=[hashlib.sha256() for _ in inputs];named=[hashlib.sha256() for _ in range(3)]
    products=np.zeros((49,3),dtype=np.float64);correction=np.zeros_like(products);coordinates=0;nonzero=np.zeros(3,dtype=np.int64)
    from assets.probe_e250_cold_sampling_cost_v2 import identity,plain
    try:
        for row in inputs:
            budget();require(identity(plain(root/row['binding']['path']))==row['identity'],'Exact original full-file identity');files.append((root/row['binding']['path']).open('rb',buffering=0))
        for tensor in layout:
            for h in named:h.update(tensor['name'].encode()+str(tuple(tensor['shape'])).encode())
            for offset in range(0,tensor['count'],chunk_coordinates):
                budget();count=min(chunk_coordinates,tensor['count']-offset);x=np.empty((49,count),dtype=np.float64)
                for i,f in enumerate(files):
                    budget();data=memoryview(x[i]).cast('B');require(f.readinto(data)==len(data),'Every original Float64 coordinate in one pass');hashes[i].update(data)
                require(np.isfinite(x).all(),'Every native input coordinate finite');g=x[46:49]
                for h,v in zip(named,g):h.update(memoryview(v).cast('B'))
                add=x@g.T-correction;total=products+add;correction=(total-products)-add;products=total
                coordinates+=count;nonzero+=np.count_nonzero(g,axis=1)
        require(coordinates==156042224 and all(f.read(1)==b'' for f in files),'Every49-file exact full156M EOF')
        for row,f,h in zip(inputs,files,hashes):
            budget();require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'] and h.hexdigest()==row['binding']['sha256'],'Every full input SHA and original handle/path identity')
    finally:
        for f in files:f.close()
    return dict(products=products,named_digests=[h.hexdigest() for h in named],coordinates=coordinates,nonzero=nonzero.tolist(),file_count=49,bytes_read=49*coordinates*8)

def geometry(np,G,cross,H,require,thresholds):
    G=np.asarray(G,dtype=np.float64);cross=np.asarray(cross,dtype=np.float64);H=np.asarray(H,dtype=np.float64)
    require(G.shape==(45,45) and cross.shape==(45,3) and H.shape==(3,3),'Full old45/new3 block dimensions')
    require(np.isfinite(G).all() and np.isfinite(cross).all() and np.isfinite(H).all() and np.all(np.diag(G)>0) and np.all(np.diag(H)>0),'Actual nonzero finite native map norms')
    require(np.allclose(H,H.T,atol=1e-10,rtol=1e-12),'Independent new3x3 cross-product symmetry');H=(H+H.T)/2
    a=np.sqrt(np.diag(G));b=np.sqrt(np.diag(H));R=G/np.outer(a,a);K=cross/np.outer(a,b);N=H/np.outer(b,b)
    x=np.linalg.solve(R,K);y=np.linalg.lstsq(R,K,rcond=1e-12)[0]
    require(np.allclose(x,y,atol=1e-9,rtol=1e-7),'Two independent old45 projection solves')
    schur=N-K.T@x;outside=np.diag(schur)
    require(float(np.linalg.eigvalsh((schur+schur.T)/2)[0])>=-1e-7 and np.all(outside<=1+1e-7),'Joint residual Gram physically PSD')
    extended=np.block([[R,K],[K.T,N]]);eig=np.linalg.eigvalsh(extended)
    require(float(eig[0])>=-1e-8,'Augmented48 normalized Gram PSD')
    ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in thresholds}
    full=np.block([[G,cross],[cross.T,H]])
    return dict(parameter_Gram48=full.tolist(),new3_joint_residual_normalized_Gram=schur.tolist(),outside_old45_squared_norm_fractions=outside.tolist(),augmented48_normalized_eigenvalues=eig.tolist(),augmented48_rank_sensitivity=ranks,all_three_parameter_directions_independent=all(v==48 for v in ranks.values()))
