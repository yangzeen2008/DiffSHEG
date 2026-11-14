# coding: utf-8
"""Mixed69-factor/remaining-affine proposal problem; no solver on import."""
from fractions import Fraction as F
from decimal import Decimal as D
import math

class Problem:
    def __init__(self,np,model,A,factor_rows,factors,x0,budget,require):
        self.np=np;self.model=model;self.A=A;self.budget=budget;self.require=require;self.base=np.asarray([r['base'] for r in model['primitive_rows']],dtype=np.float64)
        self.lower=np.asarray([float(r['lower_exact']) for r in model['primitive_rows']]);self.upper=np.asarray([float(r['upper_exact']) for r in model['primitive_rows']]);self.rows={r['primitive_index']:r for r in factor_rows};self.factors=factors
        self.sigma=math.ldexp(1.,math.frexp(max(abs(float(v)) for v in x0))[1]);self.x0=np.asarray(x0,dtype=np.float64);self.z0=self.x0/self.sigma;require((self.z0*self.sigma).tobytes()==self.x0.tobytes(),'Single exact binary coefficient-unit change')
        magnitudes=np.maximum(np.maximum(np.abs(self.base),np.maximum(np.abs(self.lower),np.abs(self.upper))),np.max(np.abs(A),axis=1)*self.sigma)
        self.scale=np.asarray([math.ldexp(1.,-math.frexp(float(v))[1]) if v else 1. for v in magnitudes]);require(np.isfinite(self.scale).all() and (self.scale>0).all(),'Positive binary row scaling')
        self.groups=model['existential_obligations'];self.OR_scale=[]
        for g in self.groups:
            ids=g['candidate_primitive_indices'];m=max(abs(float(g['bound_exact'])),max(abs(float(self.base[i])) for i in ids),max(float(np.max(np.abs(A[i])))*self.sigma for i in ids));self.OR_scale.append(math.ldexp(1.,-math.frexp(m)[1]) if m else 1.)
        self.cached_z=None;self.evaluations=0

    def evaluate(self,z):
        self.budget();np=self.np
        if self.cached_z is not None and np.array_equal(z,self.cached_z):return self.cached
        x=np.asarray(z,dtype=np.float64)*self.sigma;self.require(x.shape==(23,) and np.isfinite(x).all(),'Finite23 solver coordinates')
        values=self.base+self.A@x;gradient=self.A.copy()
        for i,row in self.rows.items():
            self.budget();a=self.factors[f'anchor_residual_{i}'];J=self.factors[f'residual_jacobian_{i}'];n=row['normalization_denominator'];residual=a+J@x
            values[i]=math.fsum(float(v)*float(v) for v in residual)/n;gradient[i]=2*(J.T@residual)/n
        self.require(np.isfinite(values).all() and np.isfinite(gradient).all(),'Finite mixed proposal model, no missing-to-zero values')
        slack=np.empty(11977,dtype=np.float64);jac=np.empty((11977,23),dtype=np.float64)
        slack[:11970:2]=(self.upper-values)*self.scale;slack[1:11970:2]=(values-self.lower)*self.scale
        jac[:11970:2]=-gradient*self.scale[:,None]*self.sigma;jac[1:11970:2]=gradient*self.scale[:,None]*self.sigma
        OR=[]
        for k,g in enumerate(self.groups):
            ids=np.asarray(g['candidate_primitive_indices']);part=values[ids];ge=g['operator']=='some_cell_ge';extreme=float(part.max() if ge else part.min());active=ids[part==extreme];sign=1 if ge else -1;bound=float(g['bound_exact'])
            slack[11970+k]=sign*(extreme-bound)*self.OR_scale[k];jac[11970+k]=sign*gradient[active].mean(axis=0)*self.sigma*self.OR_scale[k]
            OR.append(dict(metric=g['metric'],candidate_count=len(ids),tied_active_count=len(active),slack_raw=sign*(extreme-bound),witness_selected_or_persisted=False,tie_gradient='mean of all exactly tied active affine rows'))
        delta=np.asarray(z)-self.z0;objective=.5*float(delta@delta);objective_gradient=delta.copy()
        self.cached_z=np.asarray(z).copy();self.cached=(objective,objective_gradient,slack,jac,values,gradient,OR);self.evaluations+=1;return self.cached

def exact_review(model,A,rows,factors,coefficients,budget):
    """Exact real checks of serialized MIXED surrogate, never real-model admission."""
    xf=[F(float(v)) for v in coefficients];nonzero=[(j,v) for j,v in enumerate(xf) if v];lookup={r['primitive_index']:r for r in rows};values=[];violations=[];negative=[]
    for i,m in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=factors[f'anchor_residual_{i}'];J=factors[f'residual_jacobian_{i}'];total=F(0)
            for k,base in enumerate(a):
                if k%256==0:budget()
                residual=F(float(base))+sum((F(float(J[k,j]))*x for j,x in nonzero),F(0));total+=residual*residual
            value=total/lookup[i]['normalization_denominator']
        else:value=F(m['base'])+sum((F(float(A[i,j]))*x for j,x in nonzero),F(0))
        values.append(value)
        if m['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=m['key'],value_float=float(value),unmodeled_curvature=True))
        for side,excess in ((2*i,value-F(D(m['upper_exact']))),(2*i+1,F(D(m['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=m['key'],family=m['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    OR=[]
    for g in model['existential_obligations']:
        budget();bound=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=bound for v in vs) if g['operator']=='some_cell_ge' else sum(v<=bound for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    by_key={r['key']:i for i,r in enumerate(model['primitive_rows'])};face_rows=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];native_pass={}
    for g in model['native173_original_direct_guards']:
        budget();key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind'];numeric=None
        if kind=='native_component_MSE':v=values[by_key[key]];passed=0<=v<=cap;numeric=float(v)
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[by_key[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;passed=v>=0 and lo*lo<=v<=hi*hi
            if v>=0:numeric=abs(math.sqrt(float(v))-g['target_amplitude'])
        elif kind=='native_maximum_adjacent_angle':
            selected=[values[r['index']] for r in model['primitive_rows'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']];passed=bool(selected) and all(0<=v<=cap*cap for v in selected)
            if selected and all(v>=0 for v in selected):numeric=math.sqrt(float(max(selected)))
        else:
            if kind!='native_absolute_face_extreme_error':raise RuntimeError('Unknown original native guard')
            vs=[values[r['index']] for r in face_rows if r['lineage']['channel_index'] in g['group_indices']];extreme=min(vs) if g['extreme']=='min' else max(vs);v=abs(extreme-F(g['target_extreme']));passed=v<=cap;numeric=float(v)
        native_pass[key]=passed;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=passed,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=native_pass[g['metric']]) for g in model['canonical42_original_direct_guards']]
    floors=[values[r['primitive_index']]>=F(r['original_floor']['required_raw_floor']) for r in model['original1440_floor_links']]
    passed=not violations and all(g['passed'] for g in OR) and all(native_pass.values()) and all(floors)
    return dict(status='EXACT_MIXED_SURROGATE_PASSED_ONLY_NOT_REAL_ADMISSION' if passed else 'RETURNED_COEFFICIENTS_FAIL_EXACT_MIXED_SURROGATE',full11970_sides_checked=True,violations=violations,negative_unmodeled_affine_energies=negative,all_OR_groups=OR,OR_alternatives_checked=sum(r['candidate_count'] for r in OR),all173_surrogate_native_guards=native,canonical42_surrogate=canonical,passed_surrogate_native173=sum(native_pass.values()),passed_surrogate_canonical42=sum(r['mixed_surrogate_passed'] for r in canonical),passed_exact_floor1440=sum(floors),exact_mixed_surrogate_passed=passed,scientific_tolerance=0,unknown_squared_curvature_rows=2856,modeled_squared_rows=69,raw_face_affine_rows=3060,real_quality_evaluated=False,real_parameter_admitted=False,full_physical_output_proxy_review_still_required=True)
