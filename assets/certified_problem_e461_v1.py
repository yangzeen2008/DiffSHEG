# coding: utf-8
"""Exact-energy cached common-slack problem; t is auxiliary, not a model parameter."""
from fractions import Fraction as F
import math,time
from assets.certified_boundary_e460_v1 import all_slacks,down


def exact_values(model,A,rows,factors,coefficients,centered,check):
    xf=[F(float(v)) for v in coefficients];nz=[(j,v) for j,v in enumerate(xf) if v]
    lookup={r['primitive_index']:r for r in rows};values=[]
    delta=[v-F(float(c)) for v,c in zip(xf,centered['center_coefficients'])]
    for i,m in enumerate(model['primitive_rows']):
        if i%16==0:check()
        if i in lookup:
            a=centered['center_residual'] if i==44 else factors[f'anchor_residual_{i}']
            J=centered['current_residual_jacobian'] if i==44 else factors[f'residual_jacobian_{i}']
            xs=[(j,v) for j,v in enumerate(delta) if v] if i==44 else nz;total=F(0)
            for k,base in enumerate(a):
                if k%256==0:check()
                residual=F(float(base))+sum((F(float(J[k,j]))*x for j,x in xs),F(0));total+=residual*residual
            value=total/lookup[i]['normalization_denominator']
        else:value=F(m['base'])+sum((F(float(A[i,j]))*x for j,x in nz),F(0))
        values.append(value)
    return values


class CertifiedProblem:
    def __init__(self,np,numeric,model,A,rows,factors,centered,check,require):
        self.np=np;self.numeric=numeric;self.model=model;self.A=A;self.rows=rows;self.factors=factors;self.centered=centered
        self.check=check;self.require=require;self.cache={};self.pinned=set();self.passes=0;self.cache_hits=0;self.exact_seconds=0.;self.active_check=None

    def key(self,u):return (self.np.asarray(u[:23],dtype=self.np.float64)*self.numeric.sigma).tobytes()

    def pin(self,u):
        key=self.key(u);self.pinned={key};self.cache={k:v for k,v in self.cache.items() if k==key}

    def tick(self):
        (self.active_check or self.check)()

    def energy(self,u):
        self.tick();key=self.key(u)
        if key in self.cache:self.cache_hits+=1;return self.cache[key]
        np=self.np;coefficients=(np.asarray(u[:23])*self.numeric.sigma).tolist();started=time.monotonic()
        values=exact_values(self.model,self.A,self.rows,self.factors,coefficients,self.centered,self.tick)
        slacks=all_slacks(self.model,values,self.numeric.scale,self.numeric.OR_scale)
        state=self.numeric.evaluate(np.asarray(u[:23]));jac=state[3].copy();OR=[]
        for k,g in enumerate(self.model['existential_obligations']):
            self.tick();ge=g['operator']=='some_cell_ge';ids=g['candidate_primitive_indices']
            extreme=(max if ge else min)(values[i] for i in ids);active=[i for i in ids if values[i]==extreme];sign=1 if ge else -1
            jac[11970+k]=sign*state[5][active].mean(axis=0)*self.numeric.sigma*self.numeric.OR_scale[k]
            OR.append(dict(metric=g['metric'],candidate_count=len(ids),exact_tied_active_count=len(active),fixed_witness=False))
        result=dict(coefficients=coefficients,values=values,slacks=slacks,jac=np.column_stack((jac,-np.ones(11977))),OR=OR,primitive_gradients=state[5])
        self.tick();self.passes+=1;self.exact_seconds+=time.monotonic()-started
        self.cache={k:v for k,v in self.cache.items() if k in self.pinned};self.cache[key]=result
        return result

    def evaluate(self,u):
        self.require(len(u)==24 and all(math.isfinite(float(v)) for v in u),'Actual finite24 vector')
        e=self.energy(u);t=F(float(u[23]));h=self.np.asarray([down(s-t) for _,s,_ in e['slacks']])
        self.tick();return (-float(u[23]),self.np.asarray([0.]*23+[-1.]),h,e['jac'],e)


def fraction_record(value):return dict(numerator=str(value.numerator),denominator=str(value.denominator),float_diagnostic=float(value))


def review_values(model,values,coefficients,budget):
    """Original exact native/floor/canonical gates over cached exact energies."""
    from decimal import Decimal as D
    violations=[];negative=[]
    for i,m in enumerate(model['primitive_rows']):
        if i%64==0:budget()
        value=values[i]
        if m['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=m['key'],value_float=float(value),unmodeled_curvature=True))
        for side,excess in ((2*i,value-F(D(m['upper_exact']))),(2*i+1,F(D(m['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=m['key'],family=m['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    OR=[]
    for g in model['existential_obligations']:
        budget();bound=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=bound for v in vs) if g['operator']=='some_cell_ge' else sum(v<=bound for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];passed={}
    for g in model['native173_original_direct_guards']:
        budget();key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind'];numeric=None
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap;numeric=float(v)
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
            if v>=0:numeric=abs(math.sqrt(float(v))-g['target_amplitude'])
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[r['index']] for r in model['primitive_rows'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
            if vs and all(v>=0 for v in vs):numeric=math.sqrt(float(max(vs)))
        else:
            if kind!='native_absolute_face_extreme_error':raise RuntimeError('Unknown original native kind')
            vs=[values[r['index']] for r in raw if r['lineage']['channel_index'] in g['group_indices']];extreme=min(vs) if g['extreme']=='min' else max(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        passed[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=passed[g['metric']]) for g in model['canonical42_original_direct_guards']];floors=[values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links']]
    ok=not violations and all(g['passed'] for g in OR) and all(passed.values()) and all(floors)
    return dict(status='EXACT_CENTERED83_LOCAL_PASSED_ONLY' if ok else 'EXACT_CENTERED83_LOCAL_REJECTED',coefficients=[float(v) for v in coefficients],full11970_sides_checked=True,violations=violations,negative_unmodeled_affine_energies=negative,all_OR_groups=OR,OR_alternatives_checked=sum(g['candidate_count'] for g in OR),all173_surrogate_native_guards=native,canonical42_surrogate=canonical,passed_surrogate_native173=sum(passed.values()),passed_surrogate_canonical42=sum(g['mixed_surrogate_passed'] for g in canonical),passed_exact_floor1440=sum(floors),exact_mixed_surrogate_passed=ok,scientific_tolerance=0,modeled_squared_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,centered_row=44,exact_centered_coefficient_differences=True,real_quality_evaluated=False,real_parameter_admitted=False)
