"""Complete current diagnostic scalar analysis; no arrays or original producer."""
import csv,gzip,hashlib,json,math,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
OUT=P/'analysis'
PAIRS=[('AE','EE'),('EA','EE'),('EA','AE'),('AA','AE'),('AA','EA'),('AA','EE')]
def mean(x):
    x=list(x);return math.fsum(x)/len(x)
def bind(q):
    b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    def save(n,v):
        with(OUT/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
    def table(n,rows):
        with gzip.open(OUT/n,'xt',encoding='utf-8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    state=json.loads((P/'launch_state.json').read_text('utf-8'));result=json.loads((P/'result.json').read_text('utf-8'))
    proof=json.loads((P/'independent_identity_source_input_output_readback.json').read_text('utf-8'))
    assert proof['probe_native_exit']==state['native_launch_exit']==0 and result['case_profile_rows']==37440
    readback={x['remote']:x for x in state['readback_bindings']};index={};case_rows=[]
    for b in result['packets']:
        row=readback[b['path'].replace('\\','/')];q=Path(row['local']);raw=q.read_bytes();assert len(raw)==b['bytes']and hashlib.sha256(raw).hexdigest()==b['sha256']
        packet=json.loads(raw);cid=packet['case_id'];track=packet['track']
        for group,values in packet['profiles'].items():
            for support,pred in values['prediction'].items():
                target=values['target'][support];N=60 if support=='full60'else 30
                assert len(pred)==len(target)==N-1
                for lag,(a,t)in enumerate(zip(pred,target),1):
                    index[cid,track,group,support,lag]=(a,t)
                    case_rows.append(dict(case_id=cid,source=packet['source'],seed=packet['seed'],track=track,alias=packet['alias'],group=group,
                        support=support,lag=lag,ordered_pairs=2*(N-lag),prediction=a,target=t,signed_difference=a-t,absolute_difference=abs(a-t)))
    assert len(index)==len(case_rows)==37440
    table('all_37440_case_group_support_lag_rows.csv.gz',case_rows)
    cases=sorted({(x['case_id'],x['source'],x['seed'])for x in case_rows});groups=sorted({x['group']for x in case_rows})
    assert len(cases)==10 and len(groups)==8
    # Target identity is expected exact across the four current strategies.
    for cid,_,_ in cases:
        for group in groups:
            for support,N in [('full60',60),('first30',30),('later30',30)]:
                for lag in range(1,N):assert len({index[cid,t,group,support,lag][1]for t in ['EE','AE','EA','AA']})==1
    paired=[];by_source={};panels=[]
    for cand,base in PAIRS:
        for group in groups:
            for support,N in [('full60',60),('first30',30),('later30',30)]:
                for lag in range(1,N):
                    source_rows=[]
                    for source in sorted({x[1]for x in cases}):
                        seed_rows=[]
                        for cid,src,seed in cases:
                            if src!=source:continue
                            a,gt=index[cid,base,group,support,lag];b,other=index[cid,cand,group,support,lag];assert gt==other
                            row=dict(comparison=cand+'_vs_'+base,case_id=cid,source=source,seed=seed,group=group,support=support,lag=lag,
                                baseline=a,candidate=b,target=gt,delta_prediction=b-a,baseline_signed_GT=a-gt,candidate_signed_GT=b-gt)
                            paired.append(row);seed_rows.append(row)
                        assert len(seed_rows)==2
                        z=dict(comparison=cand+'_vs_'+base,source=source,group=group,support=support,lag=lag,
                            baseline=mean(x['baseline']for x in seed_rows),candidate=mean(x['candidate']for x in seed_rows),target=mean(x['target']for x in seed_rows),
                            delta_prediction=mean(x['delta_prediction']for x in seed_rows))
                        by_source[cand,base,source,group,support,lag]=z;source_rows.append(z)
                    panels.append(dict(comparison=cand+'_vs_'+base,group=group,support=support,lag=lag,
                        baseline=mean(x['baseline']for x in source_rows),candidate=mean(x['candidate']for x in source_rows),target=mean(x['target']for x in source_rows),
                        delta_prediction=mean(x['delta_prediction']for x in source_rows)))
    assert len(paired)==56160 and len(by_source)==28080 and len(panels)==5616
    table('all_56160_paired_case_lag_changes.csv.gz',paired)
    table('all_28080_paired_source_lag_changes.csv.gz',list(by_source.values()))
    table('all_5616_paired_panel_lag_changes.csv.gz',panels)
    bins=[]
    for cand,base in PAIRS:
        for group in groups:
            for support,N in [('full60',60),('first30',30),('later30',30)]:
                for scope in ['PANEL']+sorted({x[1]for x in cases}):
                    for label,lo,hi in [('short',1,9),('middle',10,29),('long',30,59)]:
                        lags=range(lo,min(hi,N-1)+1);den=sum(2*(N-l)for l in lags)
                        if den==0:continue
                        selected=[x for x in panels if x['comparison']==cand+'_vs_'+base and x['group']==group and x['support']==support]if scope=='PANEL'else[by_source[cand,base,scope,group,support,l]for l in range(1,N)]
                        selected=[x for x in selected if lo<=x['lag']<=hi]
                        v={key:math.fsum(2*(N-x['lag'])*x[key]for x in selected)/den for key in ['baseline','candidate','target','delta_prediction']}
                        bins.append(dict(comparison=cand+'_vs_'+base,group=group,support=support,source=scope,bin=label,ordered_pairs=den,**v))
    assert len(bins)==2016
    table('all_2016_source_panel_bin_changes.csv.gz',bins)
    selected=[x for x in bins if x['comparison']=='AE_vs_EE'and x['group']=='gesture/left_arm'and x['support']=='full60']
    primary={x['bin']:x for x in selected if x['source']=='PANEL'}
    H=primary['short']['delta_prediction']>=0 and primary['long']['delta_prediction']<0
    source_tests=[]
    for source in sorted({x[1]for x in cases}):
        z={x['bin']:x for x in selected if x['source']==source}
        source_tests.append(dict(source=source,short=z['short']['delta_prediction'],middle=z['middle']['delta_prediction'],long=z['long']['delta_prediction'],
            exploratory_same_sign_pattern=z['short']['delta_prediction']>=0 and z['long']['delta_prediction']<0))
    save('result.json',dict(status='COMPLETE_CURRENT_ALL40_TIME_LAG_INTERPRETATION_NOT_JOINT_QUALITY_ADMISSION',H_LT=H,
        primary_left_full60=primary,all_five_source_primary_descriptions=source_tests,
        complete_counts=dict(case=37440,paired_case=56160,paired_source=28080,paired_panel=5616,bins=2016),
        original_six_gates='ALL_REGRESSION_STOP_PRESERVED',model_or_new_physical_Q_calls=0,
        no_new_noise_seeds_training_or_inference_default=True,naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',
        original_runtime_UNKNOWNs='PRESERVED',analysis_seconds=time.monotonic()-start))
    assert time.monotonic()-start<40
    assert sum(q.stat().st_size for q in OUT.glob('*'))<4<<20
    save('analysis_manifest.json',dict(files=[bind(q)for q in OUT.glob('*')if q.is_file()],source=bind(Path(__file__))))
    print(json.dumps(dict(status='COMPLETE_FULL_LAG_ANALYSIS',H_LT=H,primary=primary,sources=source_tests,seconds=time.monotonic()-start)))
if __name__=='__main__':main()
