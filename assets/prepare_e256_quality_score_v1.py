"""Reuse frozen physical quality formulas for one-seed two-variant own chains."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def main():
    text=(ROOT/'assets/score_e251_self_history_v1.py').read_text('utf8')
    text=text.replace('logs/e251_self_history_quality_20261013','logs/e256_own_history_branch_20261013').replace('assets/score_e251_self_history_v1.py','assets/score_e256_own_history_branch_v1.py')
    text=text.replace("actual['status']=='PASS_COMPLETE_SELF_HISTORY_GENERATION' and actual['field_calls']==9600","actual['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and actual['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800)")
    start=text.index('    for result in actual[\'results\']:');end=text.index('    def samples(',start)
    text=text[:start]+'''    for result in actual['results']:
        budget();variant=result['variant'];wb=result['output_binding'];cb=result['committed_binding']
        require(bind(wb['path'])==wb and bind(cb['path'])==cb,'Actual generation raw bindings');bindings.extend((wb,cb))
        windows=np.load(ROOT/wb['path'],allow_pickle=False);committed=np.load(ROOT/cb['path'],allow_pickle=False)
        require(windows.shape==(4,16,34,192) and committed.shape==(4,180,192) and windows.dtype==committed.dtype==np.float32 and np.isfinite(committed).all(),'Original finite shapes')
        require(np.array_equal(np.concatenate([windows[:,0,:30]]+[windows[:,wi,20:30] for wi in range(1,16)],axis=1),committed),'Exact original commit assembly')
        for wi in range(1,16):require(np.array_equal(windows[:,wi,:20],windows[:,wi-1,10:30]),'Exact own variant history')
        generated[(variant,p['seed'])]=committed
        intervals=result['window_intervals'];require(len(intervals)==16,'All intervals')
        for wi,row in enumerate(intervals):
            require(row['window_index']==wi and row['seed']==p['seed']+wi and row['actual_counts']=={k:v//16 for k,v in p['cases'][variant]['expected_counts'].items()},'Original sequence, seed and actual branch counts')
            a,b=row['start_sample'],row['end_sample'];require(a['frequency_hz']==b['frequency_hz'] and b['tick']-a['tick']==row['sampling_ticks'],'Original raw QPC ticks')
        require(result['sampling_seconds']==sum(row['sampling_ticks'] for row in intervals)/intervals[0]['end_sample']['frequency_hz'],'Raw sampling sum')
    reference,candidate=actual['results'];require(reference['variant']=='reference' and candidate['variant']=='candidate','Frozen order')
    require([x['input_rng_sha256'] for x in reference['window_intervals']]==[x['input_rng_sha256'] for x in candidate['window_intervals']],'Matched actual random streams')
    require(np.array_equal(generated[('reference',p['seed'])][...,141:],generated[('candidate',p['seed'])][...,141:]),'Complete own-history expression bitwise identity')
''' +text[end:]
    text=text.replace('steps','variant').replace("for variant in (50,25):","for variant in p['order']:").replace("p['seeds']","[p['seed']]")
    text=text.replace("clips=4,seeds=2,sequence_slots_per_variant=8,physical_generated_frames_per_variant=1440","clips=4,seeds=1,sequence_slots_per_variant=4,physical_generated_frames_per_variant=720")
    text=text.replace("commit_assembly_and_history_verified=True,per_window_rng_pairs_verified=True,","commit_assembly_and_history_verified=True,per_window_rng_pairs_verified=True,complete_expression_bitwise_equal=True,")
    target=ROOT/'assets/score_e256_own_history_branch_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created physical full-chain descriptive scorer; original formulas preserved')
if __name__=='__main__':main()
