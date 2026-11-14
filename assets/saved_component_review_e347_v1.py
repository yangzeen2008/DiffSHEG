"""Independent NumPy/SciPy component signals with exact committed-frame supports."""
import math

def signals(np,root,bank,points):
    from scipy.spatial.transform import Rotation
    from assets.saved_response_attribution_e343_v1 import groups
    gesture_groups,face_groups=groups(root);rotations={};faces={};angular={}
    for label,value in points.items():
        rotations[label]=Rotation.from_rotvec((value[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        faces[label]=value[...,141:]*bank['face_std']+bank['face_mean']
        steps=rotations[label][:,:-1].swapaxes(-1,-2)@rotations[label][:,1:]
        velocity=Rotation.from_matrix(steps.reshape(-1,3,3)).as_rotvec().reshape(1,59,47,3)/(1/15)
        angular[label]=[velocity,np.diff(velocity,axis=1)/(1/15),np.diff(velocity,n=2,axis=1)/(1/15)**2]
    def support(order,region):
        endpoints=np.arange(order,60);seam=np.logical_or.reduce([(endpoints==b) if order==0 else (endpoints-order<b)&(endpoints>=b) for b in (30,40,50)])
        masks=dict(full=np.ones(len(endpoints),dtype=bool),seam=seam,interior=~seam)
        return endpoints,masks[region]
    def get(label,metric):
        _,kind,region,group=metric.split('/');order=dict(pose=0,velocity=1,acceleration=2,jerk=3,reconstruction=0)[kind.split('_',1)[1]];endpoints,mask=support(order,region)
        if kind=='gesture_pose':
            rel=rotations[label].swapaxes(-1,-2)@rotations['GT'];value=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(1,60,47,3);vector=True
        elif kind.startswith('gesture_'):value=angular[label][order-1]-angular['GT'][order-1];vector=True
        else:value=(np.diff(faces[label],n=order,axis=1)-np.diff(faces['GT'],n=order,axis=1))/(1/15)**order;vector=False
        ids=(gesture_groups if vector else face_groups)[group]
        return value[:,mask][:,:,ids],vector,endpoints[mask].tolist()
    return get,support,gesture_groups,face_groups,faces

def scalar(np,value,vector):return float(np.square(value).sum(-1).mean()) if vector else float(np.square(value).mean())

def paired_energy(np,anchor,new,vector):
    difference=new-anchor
    reduce=lambda value:float(value.sum(-1).mean()) if vector else float(value.mean())
    before=reduce(anchor*anchor);after=reduce(new*new);cross=2*reduce(anchor*difference);positive=reduce(difference*difference);delta=after-before
    if not math.isclose(delta,cross+positive,abs_tol=1e-6 if max(before,after)>1e5 else 1e-10,rel_tol=1e-9):raise ValueError('Exact saved-endpoint squared-error identity')
    return dict(before=before,after=after,actual_change=delta,endpoint_cross_term=cross,positive_squared_signal_change=positive,scope='Exact signal-space endpoint identity only. The cross term is not a parameter gradient and the positive term is not an isolated network Hessian contribution.')
