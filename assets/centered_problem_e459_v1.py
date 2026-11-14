# coding: utf-8
"""One centered row and82 immutable old factors; all original gates retained."""
from fractions import Fraction as F
from decimal import Decimal as D
import math
from assets.correction_problem_e438_v1 import Problem

class CenteredProblem(Problem):
    def __init__(self,np,model,A,rows,factors,scale_reference,centered,budget,require):
        require(len(rows)==83 and sum(r['primitive_index']==44 for r in rows)==1,'Original83 rows, replace only44')
        super().__init__(np,model,A,[r for r in rows if r['primitive_index']!=44],factors,scale_reference,budget,require)
        self.centered=centered;self.center=np.asarray(centered['center_coefficients']);self.z_center=self.center/self.sigma
        require((self.z_center*self.sigma).tobytes()==self.center.tobytes(),'Original exact binary center units')
    def evaluate(self,z):
        self.budget();np=self.np
        if self.cached_z is not None and np.array_equal(z,self.cached_z):return self.cached
        state=super().evaluate(z);values=state[4].copy();gradient=state[5].copy();x=np.asarray(z)*self.sigma
        b=self.centered['center_residual'];G=self.centered['current_residual_jacobian'];residual=b+G@(x-self.center)
        values[44]=math.fsum(float(v)*float(v) for v in residual)/400;gradient[44]=2*(G.T@residual)/400
        slack=np.empty(11977);jac=np.empty((11977,23));slack[:11970:2]=(self.upper-values)*self.scale;slack[1:11970:2]=(values-self.lower)*self.scale
        jac[:11970:2]=-gradient*self.scale[:,None]*self.sigma;jac[1:11970:2]=gradient*self.scale[:,None]*self.sigma;OR=[]
        for k,g in enumerate(self.groups):
            ids=np.asarray(g['candidate_primitive_indices']);v=values[ids];ge=g['operator']=='some_cell_ge';extreme=float(v.max() if ge else v.min());active=ids[v==extreme];sign=1 if ge else -1
            slack[11970+k]=sign*(extreme-float(g['bound_exact']))*self.OR_scale[k];jac[11970+k]=sign*gradient[active].mean(axis=0)*self.sigma*self.OR_scale[k]
            OR.append(dict(metric=g['metric'],candidate_count=len(ids),tied_active_count=len(active),slack_raw=sign*(extreme-float(g['bound_exact'])),witness_selected_or_persisted=False))
        d=np.asarray(z)-self.z_center;objective=.5*float(d@d)
        self.require(np.isfinite(values).all() and np.isfinite(gradient).all() and np.isfinite(slack).all() and np.isfinite(jac).all(),'Complete finite centered83 model')
        self.cached=(objective,d.copy(),slack,jac,values,gradient,OR);return self.cached

def exact_centered(model,A,rows,factors,coefficients,centered,budget):
    """Exact serialized centered residual differences, no rounded intercept."""
    xf=[F(float(v)) for v in coefficients];nz=[(j,v) for j,v in enumerate(xf) if v];lookup={r['primitive_index']:r for r in rows};values=[];violations=[];negative=[]
    delta=[v-F(float(c)) for v,c in zip(xf,centered['center_coefficients'])]
    for i,m in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=centered['center_residual'] if i==44 else factors[f'anchor_residual_{i}'];J=centered['current_residual_jacobian'] if i==44 else factors[f'residual_jacobian_{i}'];xs=[(j,v) for j,v in enumerate(delta) if v] if i==44 else nz;total=F(0)
            for k,base in enumerate(a):
                if k%256==0:budget()
                residual=F(float(base))+sum((F(float(J[k,j]))*x for j,x in xs),F(0));total+=residual*residual
            value=total/lookup[i]['normalization_denominator']
        else:value=F(m['base'])+sum((F(float(A[i,j]))*x for j,x in nz),F(0))
        values.append(value)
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
