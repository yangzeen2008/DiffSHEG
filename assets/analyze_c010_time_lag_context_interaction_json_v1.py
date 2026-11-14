"""Existing complete scalar tables only; no numerical framework or role launch."""
import csv,gzip,hashlib,io,json,math,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
BASE=R/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
P=R/'logs/c010_time_lag_context_interaction_JSON_20261109_v1'
ROLES=dict(P_R='AE_vs_EE',P_A='AA_vs_EA',F_R='EA_vs_EE',F_A='AA_vs_AE',total='AA_vs_EE',diagonal='EA_vs_AE')
def bind(q):
    b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    started=time.monotonic();P.mkdir(exist_ok=False);written=0;counts={};maxresidual=0
    def check():assert time.monotonic()-started<60
    def save(n,value):
        nonlocal written
        b=json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
        assert written+len(b)<=(4<<20)if n=='STOP.json'else written+len(b)<=((4<<20)-(64<<10))
        with(P/n).open('xb')as f:f.write(b)
        written+=len(b)
    class Sink:
        def __init__(self,raw):self.raw=raw
        def write(self,b):
            nonlocal written
            check();assert written+len(b)<=((4<<20)-(64<<10))
            n=self.raw.write(b);assert n==len(b);written+=n;return n
        def flush(self):self.raw.flush()
    def table(n,rows):
        with(P/n).open('xb')as raw:
            with gzip.GzipFile(fileobj=Sink(raw),mode='wb',mtime=0)as z:
                with io.TextIOWrapper(z,encoding='utf-8-sig',newline='')as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save('scope.json',dict(question='Does the lag-selective receiver effect persist in the second already-measured shared context?',
        H_LT_context='P_A left/full60 short1..9>=0 AND long30..59<0',
        definitions=ROLES,interaction='I=P_A-P_R=F_A-F_R',
        exploratory_existing_developmental_panel=True,not_independent_confirmation=True,
        no_new_cuts_sources_thresholds=True,prohibited='NPZ/GT/weights,remote,physical/model/gradient/Q,new budget or component scanning'))
    try:
        old=json.loads((BASE/'publication_lossless_v1/delivery_manifest.json').read_text('utf-8'))
        known={x['path']:x for x in old['old_raw_bindings']};inputs=[]
        def load(n):
            q=BASE/'analysis'/n;assert bind(q)==known[str(q)];inputs.append(bind(q))
            with gzip.open(q,'rt',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
        def factorial(rows,fields):
            nonlocal maxresidual
            grouped={}
            for row in rows:
                key=tuple(row[k]for k in fields);d=grouped.setdefault(key,{})
                assert row['comparison']not in d;d[row['comparison']]=float(row['delta_prediction'])
            output=[]
            for key,d in sorted(grouped.items()):
                assert set(d)==set(ROLES.values());v={k:d[cmp]for k,cmp in ROLES.items()}
                I=v['P_A']-v['P_R'];J=v['F_A']-v['F_R']
                residual=max(abs(I-J),abs(v['total']-(v['P_R']+v['F_R']+I)),abs(v['diagonal']-(v['F_R']-v['P_R'])))
                assert residual<=1e-12;maxresidual=max(maxresidual,residual)
                output.append(dict(zip(fields,key),**v,interaction=I,algebra_max_absolute_residual=residual))
            return output
        cases=factorial(load('all_56160_paired_case_lag_changes.csv.gz'),['case_id','source','seed','group','support','lag'])
        sources=factorial(load('all_28080_paired_source_lag_changes.csv.gz'),['source','group','support','lag'])
        panel=factorial(load('all_5616_paired_panel_lag_changes.csv.gz'),['group','support','lag'])
        bins=factorial(load('all_2016_source_panel_bin_changes.csv.gz'),['source','group','support','bin','ordered_pairs'])
        assert [len(x)for x in [cases,sources,panel,bins]]==[9360,4680,936,336]
        for name,rows in [('all_9360_case_factorial_lag_rows.csv.gz',cases),('all_4680_source_factorial_lag_rows.csv.gz',sources),
                          ('all_936_panel_factorial_lag_rows.csv.gz',panel),('all_336_source_panel_factorial_bins.csv.gz',bins)]:
            table(name,rows);counts[name]=len(rows)
        # Case bins are new scalar summaries of existing paired curves, with
        # the already frozen pair-count weights; no physical quantity recomputed.
        grouped={}
        for row in cases:grouped.setdefault(tuple(row[k]for k in ['case_id','source','seed','group','support']),[]).append(row)
        casebins=[]
        for key,rows in sorted(grouped.items()):
            support=key[-1];N=60 if support=='full60'else 30
            for label,lo,hi in [('short',1,9),('middle',10,29),('long',30,59)]:
                chosen=[x for x in rows if lo<=int(x['lag'])<=hi]
                if not chosen:continue
                den=sum(2*(N-int(x['lag']))for x in chosen)
                v={k:math.fsum(2*(N-int(x['lag']))*x[k]for x in chosen)/den for k in [*ROLES,'interaction']}
                casebins.append(dict(zip(['case_id','source','seed','group','support'],key),bin=label,ordered_pairs=den,**v))
        assert len(casebins)==560;table('all_560_case_factorial_bins.csv.gz',casebins)
        counts['all_560_case_factorial_bins.csv.gz']=560
        selected=[x for x in bins if x['group']=='gesture/left_arm'and x['support']=='full60']
        primary={x['bin']:x for x in selected if x['source']=='PANEL'}
        oldresult=json.loads((BASE/'analysis/result.json').read_text('utf-8'))
        assert primary['short']['P_R']==oldresult['primary_left_full60']['short']['delta_prediction']
        assert primary['long']['P_R']==oldresult['primary_left_full60']['long']['delta_prediction']
        H_R=primary['short']['P_R']>=0 and primary['long']['P_R']<0
        H_A=primary['short']['P_A']>=0 and primary['long']['P_A']<0
        desc=[]
        for source in sorted({x['source']for x in selected}-{'PANEL'}):
            z={x['bin']:x for x in selected if x['source']==source}
            desc.append(dict(source=source,short=z['short'],middle=z['middle'],long=z['long'],
                pattern_under_hR=z['short']['P_R']>=0 and z['long']['P_R']<0,
                pattern_under_hA=z['short']['P_A']>=0 and z['long']['P_A']<0))
        save('result.json',dict(status='COMPLETE_EXISTING_SCALAR_CONTEXT_INTERACTION_REVIEW_NOT_NEW_QUALITY',H_LT_under_hR=H_R,H_LT_context=H_A,
            primary_left_full60=primary,all_five_source_descriptions=desc,
            all_source_patterns_hR=sum(x['pattern_under_hR']for x in desc),all_source_patterns_hA=sum(x['pattern_under_hA']for x in desc),
            max_interaction_identity_absolute_residual=maxresidual,counts=counts,
            interpretation='Two finite context levels only;not pureG responsibility or population confirmation',
            original_all6_REGRESSION_STOP_17340costs_30cores=True,naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',
            original_runtime_UNKNOWNs_and_32MiB_and_continuous_deadline_NOT_CERTIFIED='PRESERVED',
            new_arrays_models_physical_gradients_Q_remote_budget=0,analysis_seconds=time.monotonic()-started))
        save('input_bindings.json',dict(inputs=inputs,source=bind(Path(__file__))))
        save('analysis_manifest.json',dict(files=[bind(q)for q in sorted(P.iterdir())if q.is_file()]))
        print(json.dumps(dict(status='COMPLETE_CONTEXT_INTERACTION',H_LT_context=H_A,primary=primary,
            source_patterns_hR=sum(x['pattern_under_hR']for x in desc),source_patterns_hA=sum(x['pattern_under_hA']for x in desc),bytes=written)))
    except BaseException as exc:
        save('STOP.json',dict(status='STOP_CONTEXT_SCALAR_REVIEW',error=repr(exc),counts=counts,elapsed_seconds=time.monotonic()-started,
            new_model_physical_Q_remote_calls=0));raise
if __name__=='__main__':main()
