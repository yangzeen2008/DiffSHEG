"""Re-run the frozen CPU arithmetic with a native JSON boolean."""
from unittest.mock import patch

from assets import c010_e9_first_seam_free_frames as frozen


pair, joint = frozen.pair, frozen.joint
OUT = frozen.OUT.with_name(frozen.OUT.name.removesuffix('_v1') + '_v2')
STOP = frozen.OUT / 'STOP.json'
STOP_SHA = 'fe5d23222ef7a008ba06e71bd53b2bdfe26981293a3ed9a81efd30f3bc04e14f'
CLAIM_SHA = '39fc397c06746f9846a526f0868b38b7b04c1c5ff20bc971a5422585ace574e1'


def main():
    claim = frozen.OUT / 'claim.json'
    pair.require(pair.file_hash(STOP) == STOP_SHA and pair.file_hash(claim) == CLAIM_SHA
                 and pair.file_hash(frozen.__file__) == joint.read(claim)['implementation_sha256']
                 and joint.read(STOP)['reason'] == 'Object of type bool_ is not JSON serializable'
                 and not (frozen.OUT / 'result.json').exists(), 'Bound first attempt serialization failure')
    write = pair.save

    def save(path, value):
        if path == OUT / 'claim.json':
            value = dict(value, prior_serialization_stop_sha256=STOP_SHA, prior_claim_sha256=CLAIM_SHA,
                         recovery_implementation_sha256=pair.file_hash(__file__))
        if path == OUT / 'result.json':
            value = dict(value, primary_supported=bool(value['primary_supported']))
        write(path, value)

    with patch.object(frozen, 'OUT', OUT), patch.object(pair, 'save', save):
        frozen.main()


if __name__ == '__main__':
    main()
