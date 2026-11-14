"""Preserve v3, create v4 with a state-neutral discarded diagnostic."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=(root/'assets/run_v5_hand_field_preservation_v3.py').read_text(encoding='utf-8')
s=s.replace('run_v5_hand_field_preservation_v3','run_v5_hand_field_preservation_v4').replace('analyze_v5_hand_field_preservation_v3','analyze_v5_hand_field_preservation_v4')
s=s.replace('hand_field_preservation_v3','hand_field_preservation_v4').replace("+label+'_v3'", "+label+'_v4'").replace('1800, 900, 3532','1800, 900, 3461')
s=s.replace('def audit_preservation_after_update(trainer, batch):','def _audit_preservation_after_update(trainer, batch):')
s=s.replace('def run():', '''def audit_preservation_after_update(trainer, batch):
    # A train-mode forward changes student BN even without optimizer updates.
    # This discarded diagnostic must restore those buffers before isolation QA.
    buffers={name:value.detach().clone() for name,value in trainer.encoder.named_buffers()}
    try:
        return _audit_preservation_after_update(trainer,batch)
    finally:
        with torch.no_grad():
            for name,value in trainer.encoder.named_buffers():value.copy_(buffers[name])


def run():''')
s=s.replace("    write('protocol.json', protocol)", "    protocol['probe_state_repair']='v3 passed15-window replay, zero initial auxiliary loss, original clipped-gradient parity and a discarded isolated update. Added zero-update train-mode probe then changed student BN before isolation assertion. v4 restores all student buffers around that diagnostic. No candidate, mathematical, batch, or budget expansion; no retained updates in v2/v3. Remaining cumulative main-run budget3461seconds.'\n    write('protocol.json', protocol)")
with (root/'assets/run_v5_hand_field_preservation_v4.py').open('x',encoding='utf-8') as f:f.write(s)
a=(root/'assets/analyze_v5_hand_field_preservation_v3.py').read_text(encoding='utf-8').replace('run_v5_hand_field_preservation_v3','run_v5_hand_field_preservation_v4')
with (root/'assets/analyze_v5_hand_field_preservation_v4.py').open('x',encoding='utf-8') as f:f.write(a)
