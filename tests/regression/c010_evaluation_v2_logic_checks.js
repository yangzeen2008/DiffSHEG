'use strict';
// Pure logic only: this does not instantiate a browser, DOM or media player.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../..'),E=require(path.join(root,'assets/c010_coordination_developer_logic_v2.js'));
const manifest=JSON.parse(fs.readFileSync(path.join(root,'logs/c010_coordination_developer_v2_20261024/public/trials.json'),'utf8'));
let count=0;
function test(name,fn){fn();count++;process.stdout.write('PASS '+name+'\n');}
function good(s){assert.equal(E.beginAttempt(s),true);return E.finishAttempt(s,true,[[0,4]],4,1);}
const blankForm=()=>({choice:'tie',cannot_judge_reason:null,technical_issue:E.blankObservation(),motion_quality_observations:E.blankObservation()});
test('empty export has no manufactured answers',()=>{const states=new Map(manifest.trials.map(t=>[t.trial_id,E.makeState()]));const p=E.exportPayload(manifest,'SYNTHETIC_EMPTY',new Map(),states,'synthetic_test');assert.equal(p.responses.length,0);assert.equal(p.client_observations.length,0);});
test('ended alone or duplicate ended cannot unlock a response',()=>{const s=E.makeState();assert.equal(E.finishAttempt(s,true,[[0,4]],4,1),false);assert(good(s));assert.equal(E.finishAttempt(s,true,[[0,4]],4,1),false);assert.equal(s.full_playbacks,1);});
test('partial and fragmented playback rejected',()=>{for(const ranges of [[[1,4]],[[0,1],[2,4]],[[0,2]]]){const s=E.makeState();E.beginAttempt(s);assert.equal(E.finishAttempt(s,true,ranges,4,1),false);assert.equal(s.full_playbacks,0);}});
test('seek/rate invalidation rejects an otherwise complete range',()=>{const s=E.makeState();E.beginAttempt(s);E.invalidateAttempt(s);assert.equal(E.finishAttempt(s,true,[[0,4]],4,1),false);assert.equal(s.invalid_attempts,1);});
test('wrong speed and nonended run rejected',()=>{const s=E.makeState();E.beginAttempt(s);assert.equal(E.finishAttempt(s,true,[[0,4]],4,2),false);E.beginAttempt(s);assert.equal(E.finishAttempt(s,false,[[0,4]],4,1),false);});
test('three full playbacks cap further attempts',()=>{const s=E.makeState();good(s);good(s);good(s);assert.equal(E.beginAttempt(s),false);assert.equal(s.full_playbacks,3);});
test('motion notes valid; explicit technical classification stays separate',()=>{const s=E.makeState();good(s);const f=blankForm();f.motion_quality_observations={kinds:['jitter','jump'],notes:'B有跳变，ab都抖',side:'both',at_seconds:2.7};assert(E.validResponse(f,s,4));assert.equal(f.technical_issue.kinds.length,0);});
test('technical inability without playback does not force a choice',()=>{const s=E.makeState(),f=blankForm();E.mediaError(s);assert.equal(E.validResponse(f,s,4),false);f.choice='cannot_judge';f.cannot_judge_reason='technical';assert(E.validResponse(f,s,4));assert.equal(s.full_playbacks,0);});
test('nontechnical cannot-judge needs a full viewing and a reason',()=>{const s=E.makeState(),f=blankForm();f.choice='cannot_judge';f.cannot_judge_reason='no_clear_cue';assert.equal(E.validResponse(f,s,4),false);good(s);assert(E.validResponse(f,s,4));f.cannot_judge_reason=null;assert.equal(E.validResponse(f,s,4),false);});
test('bad categorical side/time and unclassified notes rejected',()=>{for(const change of [{notes:'uncategorized'},{kinds:['jitter'],side:'C'},{kinds:['jitter'],at_seconds:NaN},{kinds:['jitter'],at_seconds:5},{kinds:['jitter','jitter']}])assert.equal(E.validObservation({...E.blankObservation(),...change},E.motionKinds,4),false);});
test('export refreshes late errors without deleting a saved choice',()=>{const states=new Map(manifest.trials.map(t=>[t.trial_id,E.makeState()])),answers=new Map(),t=manifest.trials[0],s=states.get(t.trial_id);good(s);assert(E.storeResponse(answers,t,s,blankForm()));E.mediaError(s);const p=E.exportPayload(manifest,'SYNTHETIC_LATE',answers,states,'synthetic_test');assert.equal(p.responses[0].choice,'tie');assert.equal(p.responses[0].media_errors,1);assert.equal(p.client_observations[0].media_errors,1);});
test('previously saved objects are not mutated by later form edits',()=>{const s=E.makeState(),a=new Map(),f=blankForm();good(s);E.storeResponse(a,manifest.trials[0],s,f);f.motion_quality_observations.notes='later';assert.equal(a.get(manifest.trials[0].trial_id).motion_quality_observations.notes,'');});
const states=new Map(manifest.trials.map(t=>[t.trial_id,E.makeState()])),answers=new Map();
for(const t of manifest.trials){const s=states.get(t.trial_id);good(s);const f=blankForm();if(answers.size===0)f.motion_quality_observations={kinds:['jitter','jump'],notes:'合成流程：两侧抖动',side:'both',at_seconds:2.7};E.storeResponse(answers,t,s,f);}
const roundtrip=E.exportPayload(manifest,'SYNTHETIC_JS_TO_PYTHON',answers,states,'synthetic_test');
if(process.argv[2])fs.writeFileSync(process.argv[2],JSON.stringify(roundtrip,null,2),{encoding:'utf8',flag:'wx'});
process.stdout.write(JSON.stringify({status:'PURE_LOGIC_PASS',tests:count,browser_runtime_tested:false,synthetic_fixture_only:true})+'\n');
