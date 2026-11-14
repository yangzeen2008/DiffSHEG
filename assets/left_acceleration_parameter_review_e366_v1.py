"""Stream actual parameter coordinates; fixed old vectors are not current gradients."""
import hashlib,math,os

def stream(np,root,inputs,layout,chunk_coordinates,budget,require):
    from assets.probe_e250_cold_sampling_cost_v2 import identity,plain
    require(len(inputs)==65 and len({x['binding']['path'] for x in inputs})==65,'Fixed raw48 and seventeen same-anchor complete covectors')
    files=[];digests=[hashlib.sha256() for _ in inputs];named=[hashlib.sha256() for _ in range(17)];products=np.zeros((65,17));comp=np.zeros_like(products);coordinates=0
    try:
        for x in inputs:require(identity(plain(root/x['binding']['path']))==x['identity'],'Original full input identity');files.append((root/x['binding']['path']).open('rb',buffering=0))
        for tensor in layout:
            for h in named:h.update(tensor['name'].encode()+str(tuple(tensor['shape'])).encode())
            for offset in range(0,tensor['count'],chunk_coordinates):
                budget();n=min(chunk_coordinates,tensor['count']-offset);x=np.empty((65,n),dtype=np.float64)
                for i,f in enumerate(files):data=memoryview(x[i]).cast('B');require(f.readinto(data)==len(data),'Every full Float64 coordinate');digests[i].update(data)
                require(np.isfinite(x).all(),'All fixed/new coordinate chunks finite')
                for h,value in zip(named,x[48:]):h.update(memoryview(value).cast('B'))
                add=x@x[48:].T-comp;total=products+add;comp=(total-products)-add;products=total;coordinates+=n
        require(coordinates==156042224 and all(f.read(1)==b'' for f in files),'All552 tensors and exact65-file EOF')
        for row,f,h in zip(inputs,files,digests):budget();require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(root/row['binding']['path']))==row['identity'] and h.hexdigest()==row['binding']['sha256'],'Every65 full SHA and stable original handle/path')
    finally:
        for f in files:f.close()
    return dict(products=products,named_digests=[h.hexdigest() for h in named],coordinates=coordinates,bytes_read=65*coordinates*8)

def geometry(np,G,cross,H,require):
    G=np.asarray(G);cross=np.asarray(cross);H=np.asarray(H)
    require(G.shape==(48,48) and cross.shape==(48,17) and H.shape==(17,17),'Fixed48/current17 coordinate block shapes')
    require(np.isfinite(cross).all() and np.isfinite(H).all() and np.all(np.diag(H)>0) and np.allclose(H,H.T,atol=1e-10,rtol=1e-12),'Finite nonzero current covectors and symmetric native products');H=(H+H.T)/2
    d=np.sqrt(np.diag(G));e=np.sqrt(np.diag(H));R=G/np.outer(d,d);K=cross/np.outer(d,e);T=H/np.outer(e,e);x=np.linalg.solve(R,K);y=np.linalg.lstsq(R,K,rcond=1e-12)[0]
    require(np.allclose(x,y,atol=1e-9,rtol=1e-7),'Independent fixed-span projection solves');S=T-K.T@x;extended=np.block([[R,K],[K.T,T]]);eig=np.linalg.eigvalsh(extended)
    require(float(np.linalg.eigvalsh((S+S.T)/2)[0])>=-1e-7 and float(eig[0])>=-1e-8,'Actual joint-coordinate Gram positive semidefinite')
    ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in (1e-8,1e-10,1e-12)}
    return dict(fixed48_plus_current17_coordinate_Gram=np.block([[G,cross],[cross.T,H]]).tolist(),outside_fixed48_squared_norm_fractions=np.diag(S).tolist(),normalized_joint_eigenvalues=eig.tolist(),joint_rank_sensitivity=ranks,old48_are_fixed_reference_vectors_at_theta1=True,new17_are_covectors_at_E346=True,does_not_relabel_old_gradients_as_E346_gradients=True)
