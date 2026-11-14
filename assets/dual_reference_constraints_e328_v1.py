# -*- coding: utf-8 -*-
"""Compile original quality requirements without filling missing gradients with zero."""
import math

def amplitude_scope(metric,metrics,side):
    parts=metric.split('/');begin,end=map(int,parts[2].split(':'))
    scope=metrics['full_unit_amplitude'][side] if parts[1]=='full' else metrics['amplitude'][side][begin//10]
    if (scope['start'],scope['stop'])!=(begin,end):raise ValueError('Original physical frame ownership')
    return float(scope[parts[3]][parts[4]])

def compile_requirements(quality,activity,anchor_metrics,region_order):
    if quality['metric_count']!=173 or len(quality['requirements'])!=173 or len(set(region_order))!=42:raise ValueError('Original173 and canonical42')
    available=set(region_order);face_weights=activity['derived_composite_face_gradient']['terms'];weights={k.split('/')[0]:v for k,v in face_weights.items()}
    if not math.isclose(sum(weights.values()),1.,abs_tol=1e-15):raise ValueError('Complete facial-channel partition')
    known=[];unknown=[];records=[]
    for requirement in quality['requirements']:
        metric=requirement['metric'];threshold=requirement['required_maximum']
        if requirement['scientific_tolerance']!=0 or threshold!=min(requirement['original_B1_value'],requirement['original_CFM_value']):raise ValueError('Unchanged original dual-reference requirement')
        parts=metric.split('/');row=dict(metric=metric,required_maximum=threshold,current_failure=requirement['current_failure'],scientific_tolerance=0)
        if parts[0]=='amplitude_absolute_error':
            key=parts[4]+'/'+parts[2];row['region']=key;terms=None
            if key in available:terms={key:1.};representation='existing_individual_energy_gradient'
            elif parts[4]=='face':terms={g+'/'+parts[2]:w for g,w in weights.items()};representation='exact_facial_partition_energy_gradient'
            if terms is not None:
                if not set(terms)<=available:raise ValueError('Derived gradient uses only earned canonical maps')
                target=amplitude_scope(metric,anchor_metrics,'target');anchor=amplitude_scope(metric,anchor_metrics,'prediction')**2
                lo=max(0.,target-threshold)**2;hi=(target+threshold)**2
                row.update(representation=representation,terms=terms,target_amplitude=target,anchor_energy=anchor,lower_energy=lo,upper_energy=hi,lower_change=lo-anchor,upper_change=hi-anchor,parameter_expression_available=True)
                known.append(row)
            else:
                row.update(representation='UNAVAILABLE',reason='Whole-body amplitude includes Spine/Neck/Neck1, outside the four earned limb energy maps',parameter_expression_available=False);unknown.append(row)
        else:
            reason={'component_mse':'Activity-energy gradients do not supply a verified expression for this reconstruction/temporal-error gradient',
                    'max_adjacent_angle_radians':'No verified gradient for this maximum angular increment; active endpoint must also be bound',
                    'face_range_absolute_error':'No verified gradient for this range edge and absolute target error; active channel/frame must also be bound'}.get(parts[0])
            if reason is None:raise ValueError('Unknown original criterion family')
            row.update(representation='UNAVAILABLE',reason=reason,parameter_expression_available=False);unknown.append(row)
        records.append(row)
    if len({r['metric'] for r in records})!=173 or len(known)+len(unknown)!=173:raise ValueError('Every original criterion accounted for once')
    if len(known)!=49 or len(unknown)!=124:raise ValueError('Earned coverage49, not full173')
    old={r['region']:r for r in activity['required_activity_bounds']}
    for r in known:
        if r['region'] in old:
            previous=old[r['region']]
            if not math.isclose(r['lower_energy'],previous['dual_lower_energy'],abs_tol=1e-12,rel_tol=1e-9) or not math.isclose(r['upper_energy'],previous['dual_upper_energy'],abs_tol=1e-12,rel_tol=1e-9):raise ValueError('All original42 intersected energy requirements reproduced')
    return dict(status='PARTIAL_PARAMETER_CONSTRAINT_SYSTEM_FULL173_NOT_ADMITTED',region_order=region_order,quality_records=records,known_energy_constraints=known,unrepresented_quality_constraints=unknown,
        complete_parameter_constraint_coverage=False,known_constraint_count=49,unrepresented_constraint_count=124,
        unrepresented_count_is_not_new_VJP_count=True,full173_linear_feasibility='NOT_CHECKABLE_WITH_CURRENT_EXPRESSIONS',finite_quality='NOT_CERTIFIED',new_model_evaluations=0)

def require_complete_parameter_coverage(system):
    if not system['complete_parameter_constraint_coverage'] or system['unrepresented_quality_constraints']:
        raise ValueError('Full173 optimization/admission blocked: missing criteria are not zero-gradient constraints')
    return True
