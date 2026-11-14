"""Pure saved-output physical responses; no model or optimization imports."""
import ast,math

def groups(root):
    def literal(path,name):
        tree=ast.parse((root/path).read_bytes())
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
        raise ValueError('Missing original layout literal: '+name)
    node=next(n for n in ast.parse((root/'utils/rollout_objectives.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='_groups')
    env=dict(FACIAL_CHANNELS=literal('utils/deployment_contract.py','FACIAL_CHANNELS'));exec(compile(ast.Module(body=[node],type_ignores=[]),'original_pure_group_indices','exec'),env)
    return env['_groups'](literal('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS'))

def amplitude(metrics,metric,side='prediction'):
    _,scope,span,kind,group=metric.split('/');start,stop=map(int,span.split(':'));part=metrics['full_unit_amplitude'][side] if scope=='full' else metrics['amplitude'][side][start//10]
    if (part['start'],part['stop'])!=(start,stop):raise ValueError('Exact original amplitude frame support')
    return float(part[kind][group])

def direct(metrics,metric):
    _,kind,support,group=metric.split('/');return float(metrics['component_mse'][kind][support][group])

def physical(np,root,bank,raw):
    from scipy.spatial.transform import Rotation
    gestures,faces=groups(root);rotations={};face_values={}
    for key,value in raw.items():
        rotations[key]=Rotation.from_rotvec((value[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        face_values[key]=value[...,141:]*bank['face_std']+bank['face_mean']
    def signal(point,metric):
        if metric.startswith('amplitude_absolute_error/'):
            _,scope,span,kind,group=metric.split('/');start,stop=map(int,span.split(':'))
            if kind=='face_temporal_std_coefficients':
                value=face_values[point][:,start:stop,faces[group]];return value-value.mean(axis=1,keepdims=True),False
            part=rotations[point][:,start:stop,gestures[group]];pairs=part[:,:,None].swapaxes(-1,-2)@part[:,None,:];return Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,stop-start,stop-start,len(gestures[group]),3),True
        if metric=='component_mse/face_jerk/seam/mouth_jaw':
            endpoints=np.arange(3,60);mask=np.logical_or.reduce([(endpoints-3<b)&(endpoints>=b) for b in (30,40,50)]);value=(np.diff(face_values[point],n=3,axis=1)-np.diff(face_values['GT'],n=3,axis=1))/(1/15)**3;return value[:,mask][:,:,faces['mouth_jaw']],False
        if metric=='component_mse/gesture_pose/seam/left_arm':
            pairs=rotations[point].swapaxes(-1,-2)@rotations['GT'];value=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,60,47,3);return value[:,[30,40,50]][:,:,gestures['left_arm']],True
        raise ValueError('Unrecognized one of the52 represented physical scalars: '+metric)
    return signal,gestures,faces,face_values

def reduction(np,value,vector):return float(value.sum(axis=-1).mean()) if vector else float(value.mean())

def expected_mapping(np,labels,basis,gestures,faces):
    F=np.zeros((52,48));index={k:i for i,k in enumerate(basis)}
    for i,metric in enumerate(labels):
        if metric.startswith('amplitude_absolute_error/'):
            _,scope,span,kind,group=metric.split('/')
            if group=='face':
                for sub in ('mouth_jaw','other_face'):F[i,index[sub+'/'+span]]=len(faces[sub])/len(faces['face'])
            elif group=='all':F[i,index[metric]]=1.
            else:F[i,index[group+'/'+span]]=1.
        else:F[i,index[metric]]=1.
    return F

def decomposition(np,z0,z1,vector,parameter_prediction):
    dz=z1-z0;anchor=reduction(np,z0*z0,vector);actual=reduction(np,z1*z1,vector);linear=2*reduction(np,z0*dz,vector);positive=reduction(np,dz*dz,vector);remainder=(actual-anchor)-parameter_prediction;defect=linear-parameter_prediction
    if not math.isclose(actual-anchor,linear+positive,abs_tol=1e-10,rel_tol=1e-9) or not math.isclose(remainder,positive+defect,abs_tol=1e-10,rel_tol=1e-9):raise ValueError('Independent exact endpoint energy identity')
    return dict(independent_anchor_scalar=anchor,independent_actual_scalar=actual,actual_scalar_change=actual-anchor,parameter_linear_change=parameter_prediction,actual_minus_parameter_linear=remainder,endpoint_secant_linear=linear,endpoint_positive_squared_change=positive,endpoint_secant_minus_parameter_linear=defect,scope='Exact fixed-endpoint identity only; positive energy curvature and the secant/pullback defect are measured, but network curvature, geometry and branch contributions are not separately identified. No Hessian or new-point bound.')
