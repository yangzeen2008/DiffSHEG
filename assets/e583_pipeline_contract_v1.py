"""Independent 1200-second single-new-arm runtime; never mutates the E580 module."""
from pathlib import Path
import time
import types
from assets import run_e580_matched_recipe_pilot_v3 as previous

p=types.SimpleNamespace(**vars(previous.p))
p.RUN='logs/e583_zero_expression_single_arm_20261021'
p.NS='logs/e583_zero_expression_pipeline_20261021'
p.PLAN=p.NS+'/launch_plan_v1.json'


def clock(token,stop):
    p.require(token['owner_deadline_ns']-token['owner_start_ns']==1200*10**9,'E583 original1200-second owner')
    now=time.monotonic_ns()
    p.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'E583_OWNER_DEADLINE')
    p.require(not Path(stop).exists(),'E583_STOP')
    if 'phase_deadline_ns' in token:p.require(now<token['phase_deadline_ns'],'E583_PHASE_DEADLINE')


p.clock=clock
