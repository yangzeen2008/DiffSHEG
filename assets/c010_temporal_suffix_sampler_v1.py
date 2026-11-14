"""Extract original RK4 sampler; inject only initial state, grid and observer."""
import ast,copy,hashlib

def compile_sampler(source,torch,normalize_prefix_condition,observed=True):
    tree=ast.parse(source)
    original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    methods={n.name:n for n in original.body if isinstance(n,ast.FunctionDef)}
    sample=copy.deepcopy(methods['sample'])
    original_loop=next(n for n in sample.body if isinstance(n,ast.For))
    original_math=ast.dump(original_loop,include_attributes=False)
    if observed:
        sample.args.args += [ast.arg(arg='initial_state'),ast.arg(arg='times_override'),ast.arg(arg='observer')]
        sample.args.defaults += [ast.Constant(None),ast.Constant(None),ast.Constant(None)]
        replaced=[]
        for node in sample.body:
            if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
            target=node.targets[0].id
            if target=='img' and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='randn':
                node.value=ast.parse('initial_state.clone()',mode='eval').body;replaced.append('initial_state')
            elif target=='times':node.value=ast.Name(id='times_override',ctx=ast.Load());replaced.append('times')
            elif target=='iterator':node.value=ast.parse('range(len(times)-1)',mode='eval').body;replaced.append('iterator')
        assert replaced==['initial_state','times','iterator']
        original_loop.body += ast.parse('if observer is not None:\n    observer(i+1,t_next,img)').body
        comparison=copy.deepcopy(original_loop);comparison.body=comparison.body[:-1]
        assert ast.dump(comparison,include_attributes=False)==original_math
    cls=ast.ClassDef(name='OriginalSampler',bases=[],keywords=[],decorator_list=[],body=[sample]+[copy.deepcopy(methods[name]) for name in ['_infer_device','_can_blend_axis_angle','_repair_axis_angle_output']])
    namespace=dict(torch=torch,normalize_prefix_condition=normalize_prefix_condition,__name__='bound_original_sampler')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),'bound_original_sampler','exec'),namespace)
    instance=namespace['OriginalSampler']()
    instance.sample_steps=50;instance.prefix_condition=True;instance.use_rk4=True
    instance.axis_angle_mean=instance.axis_angle_std=None;instance.gesture_dim=141
    instance.rotation_speed_limit_deg=instance.rotation_smoothing_strength=0.
    return instance,dict(original_RK4_loop_AST_sha256=hashlib.sha256(original_math.encode()).hexdigest(),original_loop_unchanged=True,observed=observed,changed_only=['initial_state','times','iterator','post_step_observer'] if observed else [])
