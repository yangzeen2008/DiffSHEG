"""Actual future signed direction materialization; no work or array on import."""
import math

class Materializer:
    def __init__(self,*,np,torch,device,protocol,require):
        require(protocol['direction_sign']==-1 and protocol['direction_raw_norm']>0,'Frozen negative sign and positive admitted norm')
        self.np,self.torch,self.device,self.protocol,self.require=np,torch,device,protocol,require
        self.direction={};self.dots=[];self.independent_dots=[];self.squared=[];self.absolute=[];self.coordinates=0

    def consume(self,item,value):
        np=self.np;need=self.require
        need(value.dtype==np.float64 and list(value.shape)==item['shape'] and item['offset']==self.coordinates,'Every original named raw-gradient coordinate')
        actual=-value/self.protocol['direction_raw_norm']
        need(np.isfinite(actual).all() and actual.dtype==np.float64,'Actual finite signed Double tangent')
        raw=value.reshape(-1);d=actual.reshape(-1)
        self.dots.append(float(raw@d));self.independent_dots.append(float(np.sum(raw*d)))
        self.squared.append(float(d@d));self.absolute.append(float(np.abs(raw*d).sum()))
        self.direction[item['name']]=self.torch.from_numpy(actual).to(self.device)
        self.coordinates+=item['count']

    def receipt(self):
        need=self.require;dot=math.fsum(self.dots);independent=math.fsum(self.independent_dots);squared=math.fsum(self.squared);absolute=math.fsum(self.absolute)
        need(self.coordinates==156042224 and len(self.direction)==552,'One complete signed direction; no partial tensor bank')
        need(abs(squared-1)<=1e-10 and abs(dot-independent)<=1e-12+1e-10*absolute,'Actual normalized direction and independent raw-gradient pairing')
        prediction=-self.protocol['direction_raw_norm']
        need(abs(dot-prediction)<=1e-12+1e-10*abs(prediction),'Actual constructed tangent agrees with fixed theoretical negative norm')
        return dict(status='ACTUAL_SIGNED_TANGENT_CONSTRUCTED_PENDING_REAL_JVP',direction_sign=-1,positive_raw_normalizer=self.protocol['direction_raw_norm'],
            actual_g_dot_constructed_d=dot,independent_g_dot_constructed_d=independent,actual_direction_squared_norm=squared,
            actual_pairing_absolute_product_sum=absolute,theoretical_negative_norm=prediction,coordinates=self.coordinates,named_tensors=len(self.direction),
            source_gradient_binding=self.protocol['signed_gradient_binding'],no_direction_file_exported=True,no_parameter_point_created=True)

def composite_review(np,captured,seed,construction,protocol,budget,require):
    from decimal import Decimal,localcontext
    budget();q=seed['cotangent'];v=captured['tangent_committed'];anchor=seed['original_anchor_committed']
    require(q.shape==v.shape==anchor.shape==(1,60,192) and q.dtype==v.dtype==np.float64 and np.isfinite(v).all(),'Full actual composite seed and real tangent')
    require(np.array_equal(anchor,captured['primal_committed']),'Same original seed anchor')
    actual=float(q.reshape(-1)@v.reshape(-1));absolute=float(np.abs(q*v).sum())
    with localcontext() as ctx:
        ctx.prec=70;independent=sum((Decimal.from_float(float(a))*Decimal.from_float(float(b)) for a,b in zip(q.reshape(-1),v.reshape(-1))),Decimal(0))
    want=construction['actual_g_dot_constructed_d'];tol=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(want)
    arithmetic=protocol['dot_abs_tolerance']+protocol['dot_rel_tolerance']*absolute
    require(abs(actual-float(independent))<=arithmetic and max(abs(actual-want),abs(float(independent)-want))<=tol,'Actual q dot JVP versus actually streamed g dot d, no theoretical substitution')
    return dict(status='PASS_ACTUAL_SIGNED_DIRECTION_COMPOSITE_ADJOINT',actual_g_dot_constructed_d=want,actual_q_dot_real_JVP=actual,independent_Decimal70_q_dot_real_JVP=str(independent),
        numerical_tolerance=tol,independent_arithmetic_tolerance=arithmetic,theoretical_negative_norm=construction['theoretical_negative_norm'],
        theory_difference_reported_separately=actual-construction['theoretical_negative_norm'],scientific_tolerance=0)
