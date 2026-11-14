"""Two analytic SO3 derivatives at saved output coordinates; no AD or new point."""
def skew(np,a):
    x,y,z=a
    return np.asarray([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def selected_geometry(np,Rotation,a,da,need):
    """a: five endpoint pairs, da: their twenty observed input tangents."""
    W=[];B=[];W2=[];B2=[];matrix_errors=[]
    for k in range(5):
        Rs=[];dRs=[];bodies=[]
        for endpoint in range(2):
            x=a[k,endpoint];v=da[:,k,endpoint];theta=float(np.linalg.norm(x));s=theta*theta;K=skew(np,x)
            R=Rotation.from_rotvec(x).as_matrix();dot=v@x
            if theta<1e-4:
                aa=1-s/6+s*s/120-s**3/5040;bb=.5-s/24+s*s/720-s**3/40320
                daa=2*dot*(-1/6+s/60-s*s/1680);dbb=2*dot*(-1/24+s/360-s*s/13440)
                jr_a=bb;jr_b=1/6-s/120+s*s/5040-s**3/362880
            else:
                aa=np.sin(theta)/theta;bb=(1-np.cos(theta))/s
                dtheta=dot/theta;daa=(theta*np.cos(theta)-np.sin(theta))/s*dtheta
                dbb=(theta*np.sin(theta)-2*(1-np.cos(theta)))/theta**3*dtheta
                jr_a=bb;jr_b=(theta-np.sin(theta))/theta**3
            R2=np.eye(3)+aa*K+bb*(K@K);dv=np.stack([skew(np,t) for t in v])
            dR=daa[:,None,None]*K+aa*dv+dbb[:,None,None]*(K@K)+bb*(dv@K+K@dv)
            body=v-jr_a*np.cross(x,v)+jr_b*np.cross(x,np.cross(x,v))
            matrix_errors.append(float(np.max(np.abs(R2-R))))
            matrix_errors.append(float(np.max(np.abs(dR-np.stack([R@skew(np,t) for t in body])))))
            Rs.append((R,R2));dRs.append(dR);bodies.append(body)
        Rl,Rr=Rs[0][0],Rs[1][0];S=Rl.T@Rr;w=Rotation.from_matrix(S).as_rotvec();angle=float(np.linalg.norm(w))
        need(1e-4<angle<np.pi-1e-8,'Five selected residuals avoid zero and pi derivative branches')
        eta=bodies[1]-bodies[0]@S
        ci=(1-.5*angle/np.tan(.5*angle))/(angle*angle)
        dw=eta+.5*np.cross(w,eta)+ci*np.cross(w,np.cross(w,eta))
        Sl=Rs[0][1];Sr=Rs[1][1];T=Sl.T@Sr;dT=np.swapaxes(dRs[0],-1,-2)@Sr+Sl.T@dRs[1]
        q=np.asarray([T[2,1]-T[1,2],T[0,2]-T[2,0],T[1,0]-T[0,1]])*.5
        dq=np.stack([dT[:,2,1]-dT[:,1,2],dT[:,0,2]-dT[:,2,0],dT[:,1,0]-dT[:,0,1]],axis=1)*.5
        sine=float(np.linalg.norm(q));cosine=float((np.trace(T)-1)*.5);t=float(np.arctan2(sine,cosine))
        ds=dq@q/sine;dc=np.trace(dT,axis1=1,axis2=2)*.5;dt=(cosine*ds-sine*dc)/(sine*sine+cosine*cosine)
        alpha=t/sine;dalpha=dt/sine-t*ds/(sine*sine)
        w2=alpha*q;dw2=alpha*dq+dalpha[:,None]*q
        W.append(w);B.append(dw.T);W2.append(w2);B2.append(dw2.T)
    return dict(residual=np.asarray(W),response=np.asarray(B),independent_residual=np.asarray(W2),
        independent_response=np.asarray(B2),maximum_rotation_matrix_derivative_identity_error=max(matrix_errors))
