"""Score actual saved outputs with one CPU arithmetic path for historical pairing."""
ARMS=('original_only','original_plus_rollout','original_plus_rollout_reconstruction')

def compare_saved_outputs(bank,cases,archived,new_arrays,check):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import compare_case
    metrics={}
    for case in cases:
        mode=case['mode'];start,stop=case['score_relative_frames']
        for arm in ARMS:
            check();data=new_arrays if arm==ARMS[2] else archived
            extras={} if mode=='cold_start' else dict(prediction_history=torch.from_numpy(data[arm+'_'+mode+'_history']),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            actual=compute_rollout_objectives(torch.from_numpy(data[arm+'_'+mode+'_commit']),torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double(),unit_kind=mode,dt=1/15,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10,**extras)
            metrics[arm,mode]=actual['metrics']
    return {
        'reconstruction_vs_archived_baseline':{c['mode']:compare_case(metrics[ARMS[0],c['mode']],metrics[ARMS[2],c['mode']]) for c in cases},
        'archived_full_vs_archived_baseline':{c['mode']:compare_case(metrics[ARMS[0],c['mode']],metrics[ARMS[1],c['mode']]) for c in cases},
        'reconstruction_vs_archived_full_descriptive':{c['mode']:compare_case(metrics[ARMS[1],c['mode']],metrics[ARMS[2],c['mode']]) for c in cases},
        'arithmetic':'All three actual raw output groups scored on CPU with the same bound objective implementation',
        'historical_reference_NOT_contemporaneous_rerun':True,
    }
