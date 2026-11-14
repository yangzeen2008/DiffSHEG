"""Source-matched RK4 scalar endpoint controls; no model, arrays or draws."""
import ast
import datetime
from fractions import Fraction as F
import hashlib
import io
import json
import math
from pathlib import Path
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_terminal_rule_reference_CPU_20261108_v1'
PREV=ROOT/'logs/c010_causal_synthesis_v7_JSON_20261108_v1'
START=time.perf_counter()

def binding(p):
    b=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def bound(p,final):
    b=next(x for x in final['files'] if x['path'].replace('\\','/')==str(p.relative_to(ROOT)).replace('\\','/'))
    assert binding(p)==b
    return json.loads(p.read_text(encoding='utf-8'))
def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [encode(x) for x in v]
    return v
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(value),f,ensure_ascii=False,indent=2);f.write('\n')

def rk4_multiplier(a,t,dt):
    k1=a(t)
    k2=a(t+dt/2)*(1+dt*k1/2)
    k3=a(t+dt/2)*(1+dt*k2/2)
    k4=a(t+dt)*(1+dt*k3)
    return 1+dt*(k1+2*k2+2*k3+k4)/6

def main():
    OUT.mkdir(exist_ok=False)
    final=json.loads((PREV/'final_state.json').read_text(encoding='utf-8'))
    question=PREV/'next_terminal_rule_question.json';q=bound(question,final)
    contract_path=PREV/'source_terminal_contract.json';contract=bound(contract_path,final)
    assert q['frozen_control']['steps']==50
    definition_path=ROOT/'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
    definition=json.loads(definition_path.read_text(encoding='utf-8'))
    spec=definition['training_definition']['backend_spec']
    old_inputs=[];raw_inputs={}
    for name in ('original_config','original_protocol','source_archive'):
        b=spec[name];p=Path(b['path']);raw=p.read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
        old_inputs.append(binding(p));raw_inputs[name]=raw
    cfg=json.loads(raw_inputs['original_config']);protocol=json.loads(raw_inputs['original_protocol'])
    with zipfile.ZipFile(io.BytesIO(raw_inputs['source_archive'])) as z:raw=z.read('models/flow_matching.py')
    sha=hashlib.sha256(raw).hexdigest()
    assert sha==contract['sha256']==protocol['source_hashes']['models/flow_matching.py']
    source=raw.decode('utf-8');tree=ast.parse(source)
    functions={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    sample=functions['sample'];inpaint=functions['sample_with_inpaint']
    expected=[
        'k1 = _velocity(img, t_curr)',
        'k2 = _velocity(img + 0.5 * d_t * k1, t_curr + 0.5 * d_t)',
        'k3 = _velocity(img + 0.5 * d_t * k2, t_curr + 0.5 * d_t)',
        'k4 = _velocity(img + d_t * k3, t_next)',
        'img = img + (d_t / 6.0) * (k1 + 2*k2 + 2*k3 + k4)',
    ]
    all_nodes={ast.dump(n,include_attributes=False) for n in ast.walk(sample)}
    assert all(ast.dump(ast.parse(s).body[0],include_attributes=False) in all_nodes for s in expected)
    assert 'torch.linspace(1.0, 0.0, steps + 1, device=device)' in ast.unparse(sample)
    assert '_velocity_inpaint(_apply_inpaint(img + d_t * k3, t_next), t_next)' in ast.unparse(inpaint)
    assert cfg['fm_sample_steps']==50 and cfg['fm_solver']=='rk4'
    assert cfg['fm_transition_blend']==0 and cfg['fm_rotation_speed_limit_deg']==0 and cfg['fm_rotation_smoothing_strength']==0
    init_source=ast.get_source_segment(source,functions['__init__'])
    assert "self.transition_blend = max(0, int(getattr(opt, 'fm_transition_blend', 7)))" in init_source
    blend_source=ast.get_source_segment(source,functions['_blend_inpaint_release'])
    repair_source=ast.get_source_segment(source,functions['_repair_axis_angle_output'])
    assert 'if self.transition_blend <= 0' in blend_source
    assert 'self.rotation_speed_limit_deg <= 0' in repair_source and 'self.rotation_smoothing_strength <= 0' in repair_source
    n=50;h=F(1,n)
    # Dirac marginal Y=0: exact v(x,t)=x/t for positive t, v(0,0)=E[Z]=0.
    # Track only the symbolic source coefficient in x(t)=c(t)*Z.
    coeff=F(1);nonterminal=0;last=None
    for step in range(n):
        t=F(n-step,n);dt=-h
        k1=coeff/t
        k2=(coeff+dt*k1/2)/(t+dt/2)
        k3=(coeff+dt*k2/2)/(t+dt/2)
        if step<n-1:
            k4=(coeff+dt*k3)/(t+dt)
            assert k1==k2==k3==k4==1
            coeff+=dt*(k1+2*k2+2*k3+k4)/6
            assert coeff==t+dt;nonterminal+=1
        else:
            endpoint_stage=coeff+dt*k3
            assert endpoint_stage==0 and k1==k2==k3==1
            k4=F(0)
            coeff+=dt*(k1+2*k2+2*k3+k4)/6
            last=dict(time=t,dt=dt,exact_input_source_coefficient=t,
                k1_source_coefficient=k1,k2_source_coefficient=k2,k3_source_coefficient=k3,
                k4_input=endpoint_stage,k4_value=0,returned_source_coefficient=coeff)
    assert coeff==h/6==F(1,300)
    # Full-rank control uses the marginal conditional mean, NOT sampled-pair Z-Y.
    def s(t):return (1-t)**2+t*t
    def a(t):return (2*t-1)/s(t)
    smooth=F(1)
    for step in range(n):smooth*=rk4_multiplier(a,F(n-step,n),-h)
    assert smooth>0 and smooth!=1
    last_multiplier=rk4_multiplier(a,h,-h)
    # Exact local endpoint error represented without cancellation in sqrt(rational)-1.
    local_square=last_multiplier**2*s(h)
    local_error=float(local_square-1)/(math.sqrt(float(local_square))+1)
    smooth_error=abs(smooth-1)
    result=dict(status='COMPLETE_SOURCE_MATCHED_RK4_TERMINAL_ORACLE_SCREEN_NOT_PROJECT_CAUSE',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_contract=dict(member='models/flow_matching.py',sha256=sha,
            stage_AST_match=True,grid='1 to 0 inclusive',steps=n,k4_last_time=0,
            config_postprocessing=dict(transition_blend=0,rotation_speed_limit_deg=0,rotation_smoothing_strength=0),
            output_limit='Under these frozen options, blend and optional rotation repair return unchanged; known mask positions are hard-replaced, free positions are not. This is source/config analysis, not a restored runtime test.',
            exact_arithmetic_limit='The oracle calculation matches RK stage control flow using exact rational times; it is not a replay of Torch FP32 linspace/tensor roundoff.'),
        degenerate_case=dict(clean='Y identically zero given fixed C in this scalar direction',
            marginal_field_positive_time='v(x,t)=x/t',endpoint_version='v(0,0)=E[Z]=0; off-support values at t=0 unspecified',
            exact_flow='x(t)=t*Z, continuous endpoint x(0)=0; ODE holds for positive times and in its a.e. integral sense',
            exact_nonterminal_steps=nonterminal,last_step=last,
            full_endpoint_source_coefficient=coeff,endpoint_mean=0,endpoint_variance=coeff*coeff,
            W2_to_target=coeff,asymptotic_formula='h/6 residual scale for natural endpoint trace, not fourth-order uniformly at this singular endpoint',
            arbitrary_memoryless_trace='If v(0,0)=c, endpoint = (h/6)*(Z-c); any finite deterministic c changes the mean but not variance h^2/36.',
            objective_identification='Changing only t=0 does not change uniform-continuous-time FM population risk. All positive-time field values and exact continuous endpoint are unchanged.',
            support_warning='Conditional per-training-Y Dirac paths do not imply this degenerate marginal after averaging Y given full C.'),
        full_rank_case=dict(clean='Y~N(0,1), independent of source Z',
            marginal_variance='s(t)=(1-t)^2+t^2',marginal_field='v(x,t)=(2t-1)/s(t)*x',
            endpoint_field='v(x,0)=-x, smooth continuation',exact_flow='x(t)=sqrt(s(t))*Z',exact_endpoint_source_coefficient=1,
            full_50_step_source_coefficient=smooth,full_50_step_W2_to_target=smooth_error,
            exact_input_last_step_multiplier=last_multiplier,exact_input_last_step_squared_source_coefficient=local_square,
            exact_input_last_step_signed_coefficient_error=local_error,
            caution='Nonzero ordinary RK4 truncation remains; this single fixed control is not an order-fit or a step-count scan.'),
        causal_scope='Oracle-positive-time correctness removes learning and optimization errors in the reference. It does not establish actual conditional rank, field accuracy, jitter/amplitude causality or quality gains.',
        model_calls=0,array_reads=0,random_draws=0,VJP=0,updates=0,remote_roles=0,generation_calls=0,quality_measurements_added=0,
        scalar_oracle_stage_evaluations=400,
        input_bindings=[binding(question),binding(contract_path),binding(definition_path)]+old_inputs,
        source_binding=binding(Path(__file__)),scalar_elapsed_seconds=time.perf_counter()-START)
    write('result.json',result)
    write('source_config_evidence.json',dict(member_sha256=sha,stage_expressions=expected,
        options={k:cfg[k] for k in ('fm_sample_steps','fm_solver','fm_transition_blend','fm_rotation_speed_limit_deg','fm_rotation_smoothing_strength')},
        functions=[dict(name=name,line=functions[name].lineno,end_line=functions[name].end_lineno,source=ast.get_source_segment(source,functions[name]))
                   for name in ('__init__','sample','sample_with_inpaint','_blend_inpaint_release','_repair_axis_angle_output')]))
    print(json.dumps(dict(status=result['status'],dirac_endpoint_coefficient=str(coeff),
        dirac_variance=str(coeff*coeff),smooth_full_W2=float(smooth_error),smooth_last_local_error=local_error,
        elapsed=result['scalar_elapsed_seconds'],model_calls=0)))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
