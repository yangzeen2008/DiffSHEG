"""One CPU-only check of the newly implemented unlike-parent composition."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_frozen_E140_arm_composition_component_CPU_20261027'


def main():
    require(not OUT.exists(),'Exclusive new component CPU verification')
    start=time.monotonic()
    files=[ROOT/'utils/c010_frozen_field_composition_v1.py',ROOT/'tests/regression/c010_frozen_field_composition_checks.py',
           Path(__file__),ROOT/'utils/c010_arm_dual_executor.py',ROOT/'utils/rollout_stage0.py',ROOT/'utils/window_stitching.py',
           ROOT/'logs/c010_frozen_E140_arm_composition_design_20261027/design_v1.json']
    bindings=[file_binding(p) for p in files]
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json',dict(status='NEW_ASYMMETRIC_COMPONENT_SYNTHETIC_CPU_ONLY',bindings=bindings,
        no_old_suites_rerun=True,synthetic_fields_are_fixed_not_learned=True,
        real_model_calls=0,checkpoint_payload_reads=0,label_payload_reads=0,new_AD=0,new_updates=0,
        external_run_budget_seconds=180,per_fixture_chain_seconds=90,real_execution_enabled=False,
        quality_evaluated=False,training_authorized=False,queued_actions=[]))
    spec=importlib.util.spec_from_file_location('new_frozen_composition_checks',files[1])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
    import torch
    import psutil
    for b in bindings:require(file_binding(b['path'])==b,'Component and old engine inputs unchanged')
    report=dict(status='PASS_NEW_FROZEN_COMPOSITION_CPU_NOT_REAL_QUALITY' if result.wasSuccessful() else 'CPU_COMPONENT_STOP',
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),test_output=stream.getvalue(),
        synthetic_model_instances=module.FixedField.instances,synthetic_model_field_calls=module.FixedField.calls,
        real_model_instances=0,real_model_field_calls=0,checkpoint_payload_reads=0,label_payload_reads=0,
        new_AD=0,new_updates=0,optimizer_instances=0,CUDA_initialized=torch.cuda.is_initialized(),
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        real_model_state_or_quality_authenticated=False,original_quality_STOP_unchanged=True,
        default_inference_changed=False,training_authorized=False,real_execution_enabled=False,queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='test_output'},indent=2))
    if not result.wasSuccessful():print(stream.getvalue());raise SystemExit(1)
    require(time.monotonic()-start<180,'Single CPU verification wall-clock budget')


if __name__=='__main__':main()
