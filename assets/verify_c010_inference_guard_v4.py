"""New live guard predicates only; synthetic metadata, no neural forward/AD."""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def check(out):
    start=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False)
    import torch
    from torch import nn
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor as Old
    from utils.c010_whitened_inference_guard_v4 import WhitenedInferenceExecutor as New,RegistryPlan,_InferenceSession
    torch.set_num_threads(1)
    def fixture(cls,inside=False):
        e=cls.__new__(cls)
        def root():
            m=nn.Module();m.opt=SimpleNamespace(expression_only=False,expCondition_gesture_only=None,gesture_only=False,other=[1,2])
            m.a=nn.Linear(2,2);m.b=nn.Identity();m.register_buffer('buf',torch.tensor([1.]));m.requires_grad_(False);m.eval();return m
        r,c,b,a=[root() for _ in range(4)]
        e._engine=SimpleNamespace(reference=r,candidate=c,residual=b)
        e.base_head,e.adapter=b,a;e._objects=(r,c,b,a);e._session=SimpleNamespace(in_candidate=inside)
        engine=e._engine
        engine._parent_versions=[(p,p._version) for m in (r,c) for p in m.parameters()]
        engine._state_versions=[(p,p._version) for m in (r,c) for p in m.state_dict(keep_vars=True).values()]
        engine._options=[(m.opt,copy.deepcopy(m.opt)) for m in (r,c)]
        e._fixed=[(q,q._version,q.detach().clone()) for q in list(b.parameters())+list(a.buffers())]
        e._registries=[(m,tuple((n,tuple(getattr(m,n).items())) for n in ('_modules','_parameters','_buffers')),getattr(m,'opt',None)) for root in e._objects for m in root.modules()]
        e._registry_plan=RegistryPlan(e._registries)
        parent_ids={id(m) for root in (r,c) for m in root.modules()}
        e._parent_rows=tuple(row for row in e._registries if id(row[0]) in parent_ids)
        e._parent_plan=RegistryPlan(e._parent_rows);e._parent_modules=tuple(row[0] for row in e._parent_rows)
        e._head_modules=tuple(m for root in (b,a) for m in root.modules())
        if cls is New:engine._unchanged_parents=lambda:e._parents(topology_checked=False)
        else:
            from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor
            engine._unchanged_parents=lambda:ArmDualTrajectoryExecutor._unchanged_parents(engine)
        if inside:c.opt.expression_only=False;c.opt.expCondition_gesture_only='pred';c.opt.gesture_only=False
        return e
    cases=[]
    def test(name,change,expected,inside=False,values=True):
        outcomes=[]
        for cls in (Old,New):
            e=fixture(cls,inside);change(e)
            try:e._guard_fixed(values=values);outcomes.append(True)
            except (ValueError,RuntimeError):outcomes.append(False)
        require(outcomes==[expected,expected],name+': '+str(outcomes));cases.append(dict(name=name,old_and_new_accept=expected))
    test('unchanged',lambda e:None,True)
    test('temporary_candidate_route',lambda e:None,True,inside=True)
    test('same_value_parameter_replacement',lambda e:setattr(e.reference.a,'weight',nn.Parameter(e.reference.a.weight.detach().clone(),requires_grad=False)),False)
    test('buffer_replacement_same_value',lambda e:setattr(e.reference,'buf',e.reference.buf.clone()),False)
    test('added_child',lambda e:setattr(e.reference,'added',nn.Identity()),False)
    test('removed_child',lambda e:delattr(e.reference,'a'),False)
    def reorder(e):value=e.reference._modules.pop('a');e.reference._modules['a']=value
    test('ordered_registry_change',reorder,False)
    test('option_object_replacement',lambda e:setattr(e.reference,'opt',copy.deepcopy(e.reference.opt)),False)
    test('nested_option_value_change',lambda e:e.reference.opt.other.append(3),False)
    test('parameter_requires_grad',lambda e:e.reference.a.weight.requires_grad_(True),False)
    test('parameter_grad_write',lambda e:setattr(e.reference.a.weight,'grad',torch.ones_like(e.reference.a.weight)),False)
    test('parameter_inplace_write',lambda e:e.reference.a.weight.add_(1),False)
    test('parent_buffer_inplace_write',lambda e:e.reference.buf.add_(1),False)
    test('head_inplace_write',lambda e:e.base_head.a.weight.add_(1),False)
    test('parent_eval_change',lambda e:setattr(e.reference.a,'training',True),False)
    test('head_eval_change',lambda e:setattr(e.base_head.a,'training',True),False)
    test('adapter_eval_change',lambda e:setattr(e.adapter.a,'training',True),False)
    test('root_replacement',lambda e:setattr(e._engine,'reference',copy.deepcopy(e.reference)),False)
    test('unexpected_inside_route',lambda e:setattr(e.candidate.opt,'gesture_only',True),False,inside=True)
    # Cached eval list must detect new descendants even at the engine-only post-field check.
    e=fixture(New);e.reference.a.add_module('late_child',nn.Identity())
    try:e._engine._unchanged_parents()
    except ValueError:cases.append(dict(name='engine_only_topology_change_rejected',old_and_new_accept=False))
    else:raise ValueError('Stale topology accepted')
    try:_InferenceSession(None).run(build_graph=True)
    except ValueError:cases.append(dict(name='graph_mode_rejected_before_run',old_and_new_accept=False))
    else:raise ValueError('Graph mode accepted')
    require(time.monotonic()-start<30,'Bounded new guard checks')
    result=dict(status='NEW_INFERENCE_GUARD_PREDICATES_PASS_NOT_RUNTIME_OR_QUALITY',checks=len(cases),cases=cases,elapsed_seconds=time.monotonic()-start,
        actual_parent_fields=0,AD=0,optimizer_instances=0,real_parameter_updates=0,synthetic_fault_mutations=True,old_suites_rerun=False,quality_evaluated=False,
        source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_whitened_inference_guard_v4.py'),file_binding(ROOT/'utils/c010_whitened_arm_executor_v3.py')],queued_actions=[])
    bounded_json(out/'CPU_check_v1.json',result);print(dict(status=result['status'],checks=len(cases),elapsed_seconds=result['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();check(a.out)
