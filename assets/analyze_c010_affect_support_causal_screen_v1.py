"""Source/metadata causal screen, not frame annotation decoding or motion measurement."""
import ast,csv,hashlib,json,re,time
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_affect_support_causal_screen_JSON_20261109_v1'
PRIOR=R/'logs/c010_recording_memory_increment_CPU_20261109_v6'
C=R/'paper-workbench/C010_CURRENT.md';REPORT=R/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v27.md'

def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,o):
    with (P/n).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main():
    started=time.monotonic();before=C.read_bytes();expected=read(PRIOR/'final_state.json')['current_after']['sha256']
    assert hashlib.sha256(before).hexdigest()==expected and not P.exists()
    planpath=R/'logs/c010_shared_audio_receiver_CPU_20261109_v1/plan.json';plan=read(planpath)
    cfgpath=Path(plan['spec']['original_config']['path']);assert bind(cfgpath)==plan['spec']['original_config'];cfg=read(cfgpath)
    matrixpath=R/'logs/c010_source_exposure_metadata_JSON_20261108_v1/source_exposure_matrix.json'
    matrix=read(matrixpath);assert len(matrix['rows'])==5
    contrastpath=R/'logs/c010_shared_audio_receiver_CPU_20261109_v1/analysis/all_five_source_causal_contrasts.csv'
    with contrastpath.open(encoding='utf-8-sig',newline='') as f:contrasts={x['source']:x for x in csv.DictReader(f)}
    selectionpath=R/'logs/c010_recording_memory_increment_design_JSON_20261109_v1/selected_48_clips_and_384_anchors.json'
    selection=read(selectionpath)
    ranges=[(0,64,'neutral'),(65,72,'happiness'),(73,80,'anger'),(81,86,'sadness'),(87,94,'contempt'),(95,102,'surprise'),(103,110,'fear'),(111,118,'disgust')]
    def classify(name):
        fields=name.split('_');assert len(fields)>=5
        kind,start,end=map(int,fields[-3:]);assert kind==0 and start==end
        labels=[label for lo,hi,label in ranges if lo<=start<=hi];assert len(labels)==1
        return dict(recording=name,speaker=fields[0],sequence_start=start,sequence_end=end,declared_affect=labels[0],label_status='INFERRED_FROM_AUTHOR_FILENAME_RULE_NOT_FRAME_CSV_VERIFIED')
    evalrows=[]
    for row in matrix['rows']:
        item=classify(row['recording']);value=float(contrasts[row['source_key']]['P'])
        item.update(source=row['source_key'],P=value,observed_source_mean_sign='positive' if value>0 else 'negative' if value<0 else 'zero')
        evalrows.append(item)
    bylabel={label:{x['observed_source_mean_sign'] for x in evalrows if x['declared_affect']==label} for _,_,label in ranges}
    same_label_same_observed_sign=all(len(x)<=1 for x in bylabel.values())
    assert not same_label_same_observed_sign and bylabel['contempt']=={'positive','negative'}
    predrows=[dict(classify(c['metadata']['clip']),split=c['split'],key=c['key']) for c in selection['clips']]
    testlabels={x['declared_affect'] for x in predrows if x['split']=='test'};evallabels={x['declared_affect'] for x in evalrows}
    assert evallabels=={'contempt','surprise'} and testlabels=={'disgust','anger','happiness','neutral'} and not testlabels&evallabels
    # Deterministic categorization of already available train/val metadata only.
    gridpath=R/'logs/c010_window_selection_provenance_JSON_20261109_v1/all_468_clip_grid_counts.csv'
    with gridpath.open(encoding='utf-8-sig',newline='') as f:grid=list(csv.DictReader(f))
    counts={split:dict(Counter(classify(x['clip'])['declared_affect'] for x in grid if x['split']==split)) for split in ('train','val')}
    assert sum(counts['train'].values())==416 and sum(counts['val'].values())==52
    # Authenticate only needed archived source leaves against their completed extraction manifest.
    srcroot=R/'logs/c010_longer_training_support_source_JSON_20261109_v1'
    oldfiles={x['path']:x for x in read(srcroot/'analysis_manifest.json')['files']}
    sourcepaths=[srcroot/'archived_source_text/datasets/beat.py.txt',srcroot/'archived_source_text/models/transformer.py.txt']
    for q in sourcepaths:assert bind(q)==oldfiles[str(q)]
    dataset=ast.parse(sourcepaths[0].read_text('utf-8'))
    names=[]
    for n in ast.walk(dataset):
        if isinstance(n,ast.FunctionDef) and n.name=='cache_generation':
            for a in ast.walk(n):
                if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='emo_each_file' for t in a.targets):names.append(dict(line=a.lineno,value=ast.dump(a.value,include_attributes=False)))
    appends=[n.lineno for n in ast.walk(dataset) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='emo_each_file' and n.func.attr in ('append','extend')]
    assert names==[dict(line=556,value='List(elts=[], ctx=Load())')] and not appends
    assert cfg['addEmoCond'] is False and cfg['addTextCond'] is False
    P.mkdir()
    save('primary_definition.json',dict(primary_sources=[dict(url='https://github.com/PantoMatrix/BEAT/blob/main/README.md#dataset',location='Dataset introduction/naming and emotion intervals'),dict(url='https://pantomatrix.github.io/BEAT/',location='Self-talk recording description')],
        definition_frozen_here=ranges,read_date_local='2026-11-09',full_external_page_not_snapshotted=True,
        no_claim='Matching sequence numbers do not certify per-frame text/time or cross-emotion exchangeability. Actual project split remains authoritative.'))
    save('five_evaluation_sources.json',evalrows);save('predictor_key_support.json',predrows)
    save('metadata_declared_affect_counts.json',dict(counts=counts,label_status='Filename-rule metadata inference only;not empirical emotion-frame annotation counts.'))
    save('condition_and_annotation_source_audit.json',dict(config=dict(addEmoCond=cfg['addEmoCond'],addTextCond=cfg['addTextCond'],emo_rep=cfg.get('emo_rep')),
        original_config=bind(cfgpath),source_bindings=[bind(q) for q in sourcepaths],
        builder_emo_assignments=names,builder_emo_append_or_extend_sites=appends,
        consequence='This archived builder would emit [-1] placeholder when emo list stays empty;existing cache payload values not reverified and must not be inferred from source alone.',
        interpretation='No explicit emo branch does not imply no affect information in audio/expression. No current-model emotion-branch activation admitted.'))
    save('hypothesis_screen.json',dict(
        status='COMPLETE_FINITE_CAUSAL_CANDIDATE_SCREEN',
        candidates=[dict(hypothesis='Coarse declared emotion label alone determines signs of the five saved source-mean receiver contrasts',falsifier='Same label with opposite observed mean signs',verdict='FALSIFIED_FOR_FINITE_SAVED_SOURCE_MEAN_DETERMINISM',witness=['Wayne88 positive','Lawrence93 negative'],population_statistical_rejection=False),
                    dict(hypothesis='Speaker/speech realization interacts with affect or content to modulate receiver response',observation='Only Lawrence93 source mean negative,Wayne88 same declared category positive;Wayne two categories both positive',verdict='UNIDENTIFIED_NOT_ADMITTED_FOR_MODEL_INTERVENTION',missing='Actual annotation support and comparable crossed observations;no pure ID-cause attribution')],
        duplicate_routes_not_reopened=['Five-source recording membership','Body-vs-common-parent jerk sensitivity','Long-window/mask/history-predictor tuning','Disabled emotion/text branch activation'],
        selected='One bounded original emotion annotation support/comparability audit,not new model generation.'))
    annotation_recordings=sorted({x['recording'] for x in evalrows}|{x['recording'] for x in predrows if x['split']=='test'});assert len(annotation_recordings)==21
    save('next_original_emotion_annotation_support_audit.json',dict(status='READY_ONE_BOUNDED_ANNOTATION_SUPPORT_AUDIT_NO_EXECUTION_GRANT',
        recordings=annotation_recordings,file_limit=21,single_file_bytes=128<<10,total_bytes=2<<20,total_rows=200000,
        required=['Locate original emotion CSV from existing declared source paths;missing/ambiguous stays missing,do not guess labels.','Freeze schema,time-range,recording identity and output checks before CSV parse.','No assignment of current60frame/anchor labels from mixed recording annotations without certified absolute-time correspondence.','Decide whether actual annotation support permits a comparable causal question;do not issue emotion-conditioning interface/training.'],
        real_CSV_parsing_host='192.168.50.158/WIN-V3J7UIJ7742/Administrator original strict pin/key',
        numerical_CSV_analysis_budget='UNISSUED;freeze new short standard-library-only scope and exits first,no old balance.',
        forbidden=['Motion/BVH rows','WAV','GT or prediction arrays','HuBERT','Models/gradients/fits','Physical/Q','Sealed outputs','Old completed runtime/predictor entry'],
        same_named_emotion_not_a_corrective_target=True))
    save('result.json',dict(status='COMPLETE_DECLARED_AFFECT_SUPPORT_AND_FINITE_SIGN_SCREEN_NOT_QUALITY',
        H_same_declared_affect_implies_same_five_observed_source_mean_sign=same_label_same_observed_sign,
        evaluation_declared_affects=sorted(evallabels),predictor_test_declared_affects=sorted(testlabels),declared_affect_support_overlap=False,
        actual_frame_annotation_verified=False,new_arrays_models_fits_physical_Q_remote_budget=0,
        preserved='Original full quality negatives,allactual gains/costs,UNKNOWNs and closed predictor route.',elapsed_metadata_seconds=time.monotonic()-started))
    save('input_bindings.json',dict(files=[bind(q) for q in [planpath,cfgpath,matrixpath,contrastpath,selectionpath,gridpath,*sourcepaths]],source=bind(Path(__file__))))
    # All new local links are now concrete before current-state publication.
    prose='\n'.join(x for x in REPORT.read_text('utf-8').splitlines() if not x.startswith('    '))
    for link in re.findall(r'\]\(([^)]+)\)',prose):
        if '://' not in link:assert (REPORT.parent/link.split('#')[0]).resolve().exists(),link
    with (P/'C010_CURRENT.before.md').open('xb') as f:f.write(before)
    marker=('**当前后续状态：** COMPLETE_DECLARED_AFFECT_SUPPORT_CAUSAL_SCREEN_READY_ONE_ORIGINAL_ANNOTATION_AUDIT_UNISSUED. '
        'Read records/2026-11-09-c010-results-discussion-draft-v27.md and logs/c010_affect_support_causal_screen_JSON_20261109_v1/final_state.json,result.json,hypothesis_screen.json,next_original_emotion_annotation_support_audit.json. '
        'AuthorBEATfilename rules implycurrent5FMsources onlycontempt/surprise;v26test4keys disgust/anger/happiness/neutral,declared support disjoint;actualframeannotationsNOT_VERIFIED. '
        'Finite same-label-same-observed-mean-sign claimfalse:Wayne88+ vsLawrence93- in declaredcontempt;notpopulationemotion test,seedheterogeneity retained. '
        'Speaker/affect/content interaction remainsunidentified,notpureIDcause orconditionalbranchrepair. '
        'FrozenaddEmoCondfalse/addTextCondfalse;archivedbuilderemo listempty/noappend impliesplaceholderonlyforsourceconstruction,notproofcurrentcacheemo values. '
        'Existingrecordingmembership andcoordinatejerksensitivity alreadycompleted,notrerun/reopened;v26proxyrouteclosed. '
        'Only next ONE_ORIGINAL_EMOTION_ANNOTATION_SUPPORT_AUDIT:fixed21recordings/21CSV max128KiB each2MiBtotal200000rows;sourceidentity/schema/time/coverage and comparability acceptreject. '
        'Missing/ambiguous kept;no hard60frame/anchorlabels frommixedannotationswithout timeproof;no source-content scanning/cache/relabel/interfacechain. '
        'AnyrealCSVanalysis onlyauthorizedLAN viaoriginalpin withnewshortbudget/exit contractfrozenbeforeparse;GRANT_UNISSUED,no oldbalance. '
        'Currentturn primarydocs/source/existingmetadata only,0arrays/models/fits/physical/Q/remote/newbudget. '
        'Original6REGRESSION_STOP17340costs30cores/fullnineIAT755each/H_P_DEFICIT_ONLYfalse andv23/25/26 results preserved. '
        'NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiBlimits/oldcontinuous180sNOT_CERTIFIED preserved. '
        'All oldentriesconsumed/noactivejob;maincause/qualifiedjointrecipe unresolved;STOP/claims/SHA/rawnull kept,no default/Git/other-serveractions.')
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M);assert n==1
    old='[结果与讨论v26](records/2026-11-09-c010-results-discussion-draft-v26.md)为当前整合稿；'
    new='[结果与讨论v27](records/2026-11-09-c010-results-discussion-draft-v27.md)为当前整合稿；[v26](records/2026-11-09-c010-results-discussion-draft-v26.md)保留；'
    assert text.count(old)==1;text=text.replace(old,new)
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert C.read_bytes()==before;C.write_bytes(after);assert C.read_bytes()==after
    save('final_state.json',dict(status='COMPLETE_DECLARED_AFFECT_SUPPORT_CAUSAL_SCREEN',
        result=bind(P/'result.json'),screen=bind(P/'hypothesis_screen.json'),report=bind(REPORT),
        current_before=dict(bytes=len(before),sha256=expected),current_backup=bind(P/'C010_CURRENT.before.md'),current_after=bind(C),
        next=bind(P/'next_original_emotion_annotation_support_audit.json'),new_data_frame_annotation_or_runtime_certification=False,
        all_prior_entries_and_data_budget_closed=True))
    save('delivery_manifest.json',dict(files=[bind(q) for q in sorted(P.iterdir()) if q.is_file()]+[bind(REPORT),bind(C),bind(Path(__file__))]))
    for b in read(P/'delivery_manifest.json')['files']:assert bind(Path(b['path']))==b
    assert sum(q.stat().st_size for q in P.iterdir() if q.is_file())<1024*1024
    print(json.dumps(dict(status='COMPLETE_DECLARED_AFFECT_SUPPORT_SCREEN',same_label_same_observed_sign=False,declared_support_overlap=False,raw_annotation_verified=False,current_sha256=bind(C)['sha256'])))

if __name__=='__main__':main()
