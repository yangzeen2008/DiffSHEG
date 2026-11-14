"""Derive the bounded bank exporter from the exercised CPU owned lifecycle."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/execute_e580_selected_bank_v1.py'


def build():
    text=(ROOT/'assets/execute_e577_saved_output_audit_v1.py').read_text('utf8').split('\ndef worker():')[0]
    text=text.replace('e577_saved_output_mechanism_audit','e580_matched_pilot_bank_and_driver').replace('e577_saved_output_audit_preflight','e580_selected_bank_preflight')
    text=text.replace('execute_e577_saved_output_audit_v1.py','execute_e580_selected_bank_v1.py').replace('E577_NONCE','E580_NONCE')
    return text+'\n'+(ROOT/'assets/worker_e580_selected_bank_body_v1.py').read_text('utf8')


if __name__=='__main__':
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as stream:stream.write(build())
