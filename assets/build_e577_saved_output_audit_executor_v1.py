"""Reuse the exercised E575 owned lifecycle, replacing only the scientific worker."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/execute_e577_saved_output_audit_v1.py'


def build():
    text=(ROOT/'assets/execute_e575_wayne_obstruction_v1.py').read_text('utf8').split('\ndef worker():')[0]
    text=text.replace('e575_wayne_necessary_obstruction','e577_saved_output_mechanism_audit').replace('e575_wayne_proof_preflight','e577_saved_output_audit_preflight')
    text=text.replace('execute_e575_wayne_obstruction_v1.py','execute_e577_saved_output_audit_v1.py').replace('E575_NONCE','E577_NONCE')
    text=text.replace('from assets.five_column_affine_proof_e571_v1 import refine_weights,verify_obstruction\n','')
    return text+'\n'+(ROOT/'assets/worker_e577_saved_output_audit_body_v1.py').read_text('utf8')


if __name__=='__main__':
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as stream:stream.write(build())
