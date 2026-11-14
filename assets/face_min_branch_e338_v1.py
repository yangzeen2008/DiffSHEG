# -*- coding: utf-8 -*-
"""NumPy exact min/absolute branch, analytic output covector and floor inventory."""
def inspect(np,output,bank,ids,names,cap=None):
    ids=list(ids);face=output[0,:,141:]*bank['face_std']+bank['face_mean'];target=bank['gt_normalized'][0,:60,141:].astype(np.float64)*bank['face_std']+bank['face_mean'];part=face[:,ids];truth=target[:,ids];flat=part.ravel();order=np.argsort(flat,kind='stable');frame,column=divmod(int(order[0]),len(ids));channel=ids[column];minimum=float(flat[order[0]]);target_min=float(truth.min());signed=minimum-target_min;gap=float(flat[order[1]]-flat[order[0]]);q=np.zeros_like(output);q[0,frame,141+channel]=float(np.sign(signed))*float(bank['face_std'][channel]);stdmax=float(np.max(bank['face_std'][ids]));radius=min(gap/(2*stdmax),abs(signed)/stdmax)
    row=dict(frame=frame,channel_index=channel,channel_name=names[channel],minimum=minimum,target_minimum=target_min,signed_error=signed,absolute_error=abs(signed),absolute_error_sign=float(np.sign(signed)),exact_active_count=int(np.count_nonzero(flat==minimum)),runner_up_gap=gap,strict_output_Linf_branch_radius=radius,branch_radius_is_not_a_parameter_step_bound=True)
    if cap is not None:
        floor=target_min-cap;ceiling=target_min+cap;cells=[]
        for t in range(60):
            for ch in ids:
                value=float(face[t,ch]);std=float(bank['face_std'][ch]);cells.append(dict(frame=t,channel_index=ch,channel_name=names[ch],flattened_output_index=t*192+141+ch,output_normal_scale=std,anchor_value=value,required_raw_floor=floor,lower_required_output_delta=(floor-value)/std,physical_floor_slack=value-floor,current_lower_violation=value<floor))
        row.update(required_minimum_lower=floor,required_minimum_upper=ceiling,all_cells_meet_lower=bool(np.all(part>=floor)),some_cell_meets_upper=bool(np.any(part<=ceiling)),native_min_error_gate=abs(signed)<=cap,current_violating_cell_count=sum(c['current_lower_violation'] for c in cells),required_minimum_rise=max(0.,floor-minimum),fixing_only_current_minimum_coordinate_cannot_satisfy_floor=sum(c['current_lower_violation'] for c in cells)>1)
        return row,q,cells
    return row,q
