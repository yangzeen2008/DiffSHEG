"""Independent C/E protocol identity. Loading metadata never admits training."""
import hashlib
import json
from pathlib import Path

from utils.c010_original_endpoint_driver import C,E,RECIPES,tasks,require

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'logs/c010_ce_contract_20261025/ce_protocol_v1.json'
SCHEMA='c010_original_objective_vs_endpoint_protocol_v1'
TERMS=('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
       'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec')


def protocol_sha(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def load_contract():
    from utils.c010_arm_screen_gate import read_json
    p=read_json(PROTOCOL)
    require(p['schema']==SCHEMA and p['recipes']==list(RECIPES),'Independent C/E protocol required')
    require(p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is False,
            'This saved version is preparation-only; no edited-flag launch')
    require(sum(t.field_cap for t in tasks(p))==p['field_cap']==153824,'C/E call ledger')
    return p


def require_execution_admission():
    load_contract()
    raise ValueError('Frozen C/E protocol is execution-disabled; no model, optimizer or worker launch admitted')
