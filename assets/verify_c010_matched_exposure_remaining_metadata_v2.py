"""Affected metadata and cumulative clocks only; no payload or neural worker."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_remaining_once_lan_v1 as A
from assets import c010_matched_exposure_remaining_scope_v1 as S
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_once_lan_v1 as O

def main():
    import psutil
    began=time.monotonic();p=psutil.Process()
    report=dict(status='PENDING',identity=dict(pid=p.pid,create_time=p.create_time()),checks=[],
        model_calls=0,array_payload_reads=0,quality_decisions=0,grants_issued=0,metadata_only=True)
    def check(name,value):
        assert value,name
        report['checks'].append(name)
    def reject(name,fn):
        try:fn()
        except (RuntimeError,ValueError,PermissionError):report['checks'].append(name);return
        raise AssertionError('Accepted '+name)
    try:
        d=json.loads((A.PREP/'definition.json').read_text('utf-8'))
        material_file=ROOT/'logs/c010_matched_exposure_materials_CPU_20261108_v2/material_index.json'
        raw=material_file.read_bytes()
        import hashlib
        assert len(raw)==d['material_index']['bytes'] and hashlib.sha256(raw).hexdigest()==d['material_index']['sha256']
        material=json.loads(raw)
        issued=10000.;family=A.OUTPUT
        small=dict(path=str(family/'endpoints_update0030.json'),bytes=17,sha256='a'*64)
        proto=E.protocol_from_definition(d['evaluation_definition'],family=str(family),family_root=family,
            endpoints=d['endpoints'],saved_endpoints_binding=small,training_closure_binding=d['origin']['closure'],
            owner_started=issued-d['carried_research_seconds'],worker_active_started=issued-d['carried_evaluation_seconds'],
            nonce='FAKE_METADATA_ONLY_NOT_GRANT',material=material)
        proto.update(completed_training_origin=d['origin'],completed_generation_origin=d['completed_generation_origin'],
            continuation_issued=issued,continuation_phase_caps=d['continuation_phase_caps'])
        permit=dict(schema='c010_matched_exposure_evaluation_permit_v1',protocol_sha256=E.E.digest(proto),single_attempt=True,family=proto['family'])
        E.closed_gate(proto,permit);manifest=S.manifest(proto,123)
        check('real-endpoint-metadata-under-exact-old-family-new-output',manifest['output_root']==str(family/'evaluation')
            and manifest['family']==str(family) and manifest['current_endpoints']==d['endpoints'])
        check('no-evaluation-or-research-clock-renewal',proto['worker_active_deadline']==min(issued+4200-d['carried_evaluation_seconds'],
            issued+7200-d['carried_research_seconds']-300))
        check('exact30-current-opaque-inputs-no-other-family',all(any(x['path']==row['path'] for x in manifest['read_only_files'])
            for row in d['completed_generation_origin']['captures']))
        check('only-ten-E9-metric-copy-bindings-and-GT-barrier',len(manifest['carried_current_E9_metric_bindings'])==10
            and all(row['path'] in manifest['generation_gated_files'] for row in manifest['carried_current_E9_metric_bindings'].values()))
        for label,mutation in [('foreign-training-family',lambda p:p['completed_training_origin'].update(family='FOREIGN')),
            ('foreign-generation-family',lambda p:p['completed_generation_origin'].update(family='FOREIGN')),
            ('foreign-generation-capture',lambda p:p['completed_generation_origin']['captures'][0].update(path=str(ROOT/'other.npz')))]:
            changed=copy.deepcopy(proto);mutation(changed)
            reject(label+'-rejected',lambda:S.manifest(changed,123))
        changed=copy.deepcopy(proto);changed['worker_active_deadline']+=1
        reject('one-second-deadline-refresh-rejected',lambda:E.closed_gate(changed,dict(permit,protocol_sha256=E.E.digest(changed))))
        # Self-contained synthetic identity/clock. No attest()/grant issuer or IO installation.
        owner=dict(pid=11,create_time=1.);subject=dict(pid=12,create_time=2.)
        nonce=proto['nonce'];old_nonce=os.environ.get('C010_TRAINING_NONCE');os.environ['C010_TRAINING_NONCE']=nonce
        attestation=dict(subject_pid=12,subject_create_time=2.,owner_pid=11,owner_create_time=1.,role='worker',nonce=nonce,
            protocol_sha256=E.E.digest(proto))
        grant=dict(schema='c010_matched_exposure_evaluation_grant_v1',role='worker',owner=owner,root=proto['root'],protocol=proto,
            permit=permit,attestation=attestation,backend_spec=proto['backend_spec'],io_manifest=manifest,
            worker_active_started=proto['worker_active_started'],worker_active_deadline=proto['worker_active_deadline'],
            worker_cleanup_deadline=min(proto['owner_started']+7200,proto['worker_active_deadline']+120))
        clock=[issued]
        ctx=S.EvaluationContext(grant,identity=lambda:dict(current=subject,ancestors=[owner]),clock=lambda:clock[0])
        ctx.authorize()
        check('setup-uses-only-original-remaining96-seconds',ctx.phase_deadline==issued+d['continuation_phase_caps']['SETUP'])
        ctx.check=lambda **kw:None
        ctx.enter_phase('GENERATE_ALL30')
        check('opaque-copy-phase-uses-only-original-remaining782-seconds',ctx.phase_deadline==issued+d['continuation_phase_caps']['GENERATE_ALL30'])
        clock[0]=ctx.phase_deadline+0.001
        reject('expired-copy-phase-cannot-advance-renewal',lambda:ctx.enter_phase('PREPARE_SCORING_INPUTS'))
        if old_nonce is None:os.environ.pop('C010_TRAINING_NONCE',None)
        else:os.environ['C010_TRAINING_NONCE']=old_nonce
        check('single-generator-dispatch-seam-compiled-with-risk-score-math-kept',callable(S.evaluation_port()))
        from assets.c010_matched_exposure_remaining_cpu_entry_lan_v1 import body
        check('unchanged-physical-JSON-CPU-body-compiled',callable(body()))
        for relative in d['new_delivery_sources']:
            compile((ROOT/relative).read_text('utf-8'),relative,'exec')
        controller=ROOT/'tools/lan-training-setup/Continue-Matched-Exposure-Risk-Metrics-v1.py'
        compile(controller.read_text('utf-8'),str(controller),'exec')
        spec=importlib.util.spec_from_file_location('remaining_controller_parse_only',controller)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with (A.PREP/'launch.ps1').open('xb') as stream:stream.write(module.launch_script().encode('utf-8-sig'))
        # Only parser execution occurs later. Never invoke this launch script here.
        script="$tokens=$null;$errors=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('"+str(A.PREP/'launch.ps1')+"',[ref]$tokens,[ref]$errors);if($errors.Count){$errors|ForEach-Object{$_.Message};exit 1};'PARSE_ONLY_PASS'"
        with (A.PREP/'parse_only.ps1').open('x',encoding='utf-8-sig') as stream:stream.write(script)
        check('no-Torch-NumPy-or-real-neural-activation','torch' not in sys.modules and 'numpy' not in sys.modules
            and not A.OUTPUT.exists() and not (A.PREP/'launch_claim.json').exists())
        report['status']='PASS_REMAINING_METADATA_CLOCK_CONTROLS_NOT_QUALITY'
    except BaseException as exc:
        report.update(status='STOP',error=repr(exc));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-began
        with (A.PREP/'metadata_control_result_v2.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
        print(json.dumps(dict(status=report['status'],checks=len(report['checks']),identity=report['identity'])))

if __name__=='__main__':main()
