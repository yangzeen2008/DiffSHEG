"""Repair original leaf-loader wiring in a fresh CPU namespace; no formula edit."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    old=ROOT/'assets/prepare_e523_cross_clip_contract_v1.py';new=ROOT/'assets/prepare_e523_cross_clip_contract_r2.py'
    s=old.read_text(encoding='utf8')
    s=s.replace('assets/prepare_e523_cross_clip_contract_v1.py','assets/prepare_e523_cross_clip_contract_r2.py')
    s=s.replace('logs/e523_cross_clip_adapter_and_contract_20261020','logs/e523_cross_clip_adapter_and_contract_20261020_r2')
    s=s.replace("('models','trainers','datasets')","('models','trainers','mmcv')")
    marker='    from assets.cross_clip_contract_e523_v1 import adapt,profile_output,compile_contract,review_output'
    assert s.count(marker)==1
    s=s.replace(marker,"    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves\n    physical_leaves(read('logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json'),budget)\n"+marker)
    marker='paths=[SOURCE,HELPER,';assert s.count(marker)==1
    s=s.replace(marker,"paths=[SOURCE,HELPER,'assets/audit_e376_saved_anchor_fixed_point_v1.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py',")
    compile(s,str(new),'exec')
    with new.open('x',encoding='utf8',newline='\n') as f:f.write(s)
    print('Repaired physical leaf loading only, fresh CPU namespace and unchanged contract helper')


if __name__=='__main__':main()
