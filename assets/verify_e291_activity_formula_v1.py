# -*- coding: utf-8 -*-
"""Scalar derivative replay and theory figure for the rejected activity guard."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
NS='logs/e291_activity_objective_audit_20261014'

def main():
    r=json.loads((ROOT/NS/'objective_review_v1.json').read_bytes());plan=json.loads((ROOT/NS/'offline_plan_v1.json').read_bytes())
    p.require(r['status']=='REJECT_RELATIVE_ACTIVITY_OBJECTIVE_BOUNDARY_GRADIENTS' and r['static_prediction_positive_loss_but_numerically_zero_gradient'] and r['quiet_target_positive_loss_but_numerically_zero_gradient'],'Actual boundary rejection retained')
    for b in plan['source_bindings']+plan['protected_bindings']+plan['raw_bindings']+[r['cotangent_binding']]:p.require(p.snapshot(b['path'])['binding']==b,'Exact archived inputs and loss source')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'Scalar CPU derivative review')
    rows=[x for case in r['actual_output_review']+r['labelled_controls'] for x in case['records']]
    P=torch.tensor([x['prediction_energy'] for x in rows],dtype=torch.float64,requires_grad=True);G=torch.tensor([x['target_energy'] for x in rows],dtype=torch.float64)
    S=P+G;D=torch.where(S>0,S,torch.ones_like(S));loss=(P-G).square()/D.square();d=torch.autograd.grad(loss.sum(),P)[0].detach().numpy()
    values=loss.detach().numpy();max_scaled=0.
    for i,row in enumerate(rows):
        expected=row['closed_form_dloss_dP'];max_scaled=max(max_scaled,abs(float(d[i])-expected)/max(1,abs(expected)))
        p.require(math.isclose(float(values[i]),row['loss'],rel_tol=1e-12,abs_tol=1e-12) and math.isclose(float(d[i]),expected,rel_tol=1e-9,abs_tol=1e-9),'All324 scalar values and analytic derivatives')
    p.require(len(rows)==324 and all(x['output_gradient_maxabs']>1e-8 for x in r['actual_output_review']),'Actual nonconstant output graphs have finite nonzero gradients; failure is not global graph disconnection')
    with np.load(ROOT/r['cotangent_binding']['path'],allow_pickle=False) as z:
        p.require(len(z.files)==22,'Every real/labelled output cotangent retained');count=0
        for key in z.files:
            a=z[key];p.require(a.shape==(1,60 if '_cold_start_' in key else 40,192) and a.dtype==np.float64 and np.isfinite(a).all(),'Complete actual CPU output gradient values');count+=a.size
    # Theory plots have a normalized scalar parameter, not altered model output.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    alpha=np.linspace(0,2.5,601);F=(alpha*alpha-1)**2/(alpha*alpha+1)**2;derivative=8*alpha*(alpha*alpha-1)/(alpha*alpha+1)**3
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    axes[0].plot(alpha,F,color='#2563eb');axes[0].scatter([0,1],[1,0],color=['#dc2626','#059669'],zorder=3);axes[0].set_title('Dynamic target: loss');axes[0].set_ylabel('Relative energy loss')
    axes[1].plot(alpha,derivative,color='#2563eb');axes[1].axhline(0,color='#64748b',lw=.8);axes[1].scatter([0],[0],color='#dc2626',zorder=3);axes[1].set_title('Dynamic target: first derivative');axes[1].set_ylabel('d loss / d amplitude scale')
    axes[2].plot(alpha[1:],np.ones_like(alpha[1:]),color='#d97706');axes[2].scatter([0],[1],facecolors='white',edgecolors='#d97706',zorder=3);axes[2].scatter([0],[0],color='#059669',zorder=3);axes[2].set_ylim(-.05,1.15);axes[2].set_title('Quiet target: flat positive penalty');axes[2].set_ylabel('Loss (zero at exact joint zero)')
    for ax in axes:ax.set_xlabel('Prediction amplitude scale');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Boundary failure of a standalone relative-activity guard\nTheory curve; controlled-output gradient checks confirm the two boundaries',fontsize=12)
    out=ROOT/NS;fig.savefig(out/'activity_boundary_v1.png',dpi=220);fig.savefig(out/'activity_boundary_v1.pdf');plt.close(fig)
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model/GPU in scalar proof')
    review=dict(status='PASS_324_SCALAR_ACTIVITY_FORMULA_DERIVATIVES_REJECTION_RETAINED',source_binding=p.snapshot('assets/verify_e291_activity_formula_v1.py')['binding'],objective_review_binding=p.snapshot(NS+'/objective_review_v1.json')['binding'],scalar_rows=324,all_scalar_losses_and_derivatives_match=True,max_scaled_derivative_difference=max_scaled,raw_cotangent_arrays=22,raw_cotangent_values=count,real_output_graphs_all_nonzero=True,formula_static_point='P=0,G>0: dF/dP=-4/G but dP/doutput=0, composed first gradient0; stationary point, not a proven local minimum',formula_quiet_point='G=0,P>0: F=1 independent of P, dF/dP=0',jointzero_discontinuity='At P=G=0 assigned0; approach along G=0 gives1. No continuous extension on all nonnegative energies.',figure_bindings=[p.snapshot(NS+'/activity_boundary_v1.'+s)['binding'] for s in ('png','pdf')],scope='Same author, separate scalar autograd vs closed-form math; theory curve does not represent newly generated animation.',candidate_closed=True,model_load=False,GPU=False,optimizer_updates=0,quality='NOT_EVALUATED',independent_review=False)
    with (out/'scalar_formula_review_v1.json').open('x',encoding='utf8') as f:json.dump(review,f,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=review['status'],binding=p.snapshot(NS+'/scalar_formula_review_v1.json')['binding'],cotangent_values=count,max_scaled_derivative_difference=max_scaled)))

if __name__=='__main__':main()
