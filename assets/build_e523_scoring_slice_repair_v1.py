"""Match original Scott replay's explicit source0 GT support; no formula edit."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    text=(ROOT/'assets/prepare_e523_cross_clip_contract_r2.py').read_text('utf8')
    text=text.replace('assets/prepare_e523_cross_clip_contract_r2.py','assets/prepare_e523_cross_clip_contract_r3.py')
    text=text.replace('logs/e523_cross_clip_adapter_and_contract_20261020_r2','logs/e523_cross_clip_adapter_and_contract_20261020_r3')
    marker="    old=arrays(plan['saved_reference_outputs_binding']['path']);candidate="
    assert text.count(marker)==1
    text=text.replace(marker,"    score['gt_normalized']=original_bank['gt_normalized'][0:1,:64].copy()\n"+marker)
    compile(text,'assets/prepare_e523_cross_clip_contract_r3.py','exec')
    with (ROOT/'assets/prepare_e523_cross_clip_contract_r3.py').open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print('Matched source0 visible64 GT slice for original saved replay; helper and all guards unchanged')


if __name__=='__main__':main()
