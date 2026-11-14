# -*- coding: utf-8 -*-
"""Prepare a no-network offline interface and an actually empty response template."""
from pathlib import Path
import hashlib,json,re,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_neutral_readability_package_20261021';OUT=ROOT/NS
def bind(p):
    f=ROOT/p;return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    r=json.loads((OUT/'media_result_v1.json').read_text('utf8'));m=json.loads((OUT/'public/trials.json').read_text('utf8'))
    assert r['all_master_RGB_PCM_exact'] and r['same_control_raw_difference_zero']
    assert bind(r['public_manifest_binding']['path'])==r['public_manifest_binding']
    template='assets/c010_neutral_readability_index_v1.html';source=(ROOT/template).read_text('utf8');assert source.count('__PUBLIC_MANIFEST__')==1
    html=source.replace('__PUBLIC_MANIFEST__',json.dumps(m,ensure_ascii=False,separators=(',',':')))
    assert not re.search(r'private_answer|source_index|speaker|gesture_index|expression_indices|seed|Wayne|Scott|Solomon|Lawrence|144123|244123|原配|交换',html)
    with (OUT/'public/index.html').open('x',encoding='utf8',newline='\n') as f:f.write(html)
    empty=dict(package_id=m['package_id'],version=1,responses=[]);save('public/empty-responses.json',empty)
    schema={"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["package_id","version","responses"],"additionalProperties":False,
      "properties":{"package_id":{"const":m['package_id']},"version":{"const":1},"responses":{"type":"array","maxItems":24,"items":{"type":"object","required":["trial_id","choice","confidence","display_issue"],"additionalProperties":False,
        "properties":{"trial_id":{"enum":[t['trial_id'] for t in m['trials']]},"choice":{"enum":["same","different","unable"]},"confidence":{"anyOf":[{"type":"null"},{"type":"integer","minimum":1,"maximum":5}]},"display_issue":{"type":"string","maxLength":500}}}}}}
    save('public/response-schema.json',schema)
    scoring='assets/score_c010_E9_readability_v1.py'
    cmd=[sys.executable,'-B','-X','utf8',str(ROOT/scoring),str(OUT/'public/empty-responses.json')]
    completed=subprocess.run(cmd,capture_output=True,check=True,timeout=15);result=json.loads(completed.stdout)
    assert result['status']=='NO_HUMAN_RESPONSES' and result['human_responses']==0 and result['scores'] is None
    save('empty_response_score_readback_v1.json',result)
    # Check real frozen IDs without generating or saving observer answers.
    manifest_ids=[t['trial_id'] for t in m['trials']]
    assert len(manifest_ids)==len(set(manifest_ids))==24
    assert manifest_ids==[t['trial_id'] for t in r['results']]
    for t in m['trials']:
        assert set(t)=={'trial_id','video','duration_seconds'} and t['video']=='media/'+t['trial_id']+'.mp4' and t['duration_seconds']==4
    files=sorted(f for f in (OUT/'public').rglob('*') if f.is_file())
    expected={'index.html','trials.json','empty-responses.json','response-schema.json'}|{t['video'] for t in m['trials']}
    assert {f.relative_to(OUT/'public').as_posix() for f in files}==expected
    archive=OUT/'public_package_v1.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED) as z:
        for f in files:z.write(f,f.relative_to(OUT/'public').as_posix())
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==expected and z.testzip() is None
    save('interface_preparation_v1.json',dict(status='OFFLINE_INTERFACE_EMPTY_TEMPLATE_AND_RESPONSE_SCHEMA_PREPARED',
        input_bindings=[bind(NS+'/media_result_v1.json'),r['public_manifest_binding'],bind(template),bind(scoring),bind('assets/prepare_c010_E9_neutral_readability_interface_v1.py')],
        public_file_bindings=[bind(NS+'/public/'+n) for n in ('index.html','trials.json','empty-responses.json','response-schema.json')],
        public_label_scan_passed=True,public_trials_match_frozen_order=True,empty_response_score_binding=bind(NS+'/empty_response_score_readback_v1.json'),
        public_only_archive_binding=bind(NS+'/public_package_v1.zip'),archive_entries=28,
        actual_human_responses=0,browser_test_pending=True,network_calls=0,server_started=False,human_readability_or_coordination_accepted=False,human_study_ready=False))
    print('PREPARED_OFFLINE_INTERFACE_NO_HUMAN_RESPONSES')
if __name__=='__main__':main()
