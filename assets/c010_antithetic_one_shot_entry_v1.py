"""Only separately activated current zero-update owner/child may pass the bridge."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v1 as B


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--owned-child':B.child_main(sys.argv[2])
    else:
        B.O.require(not sys.argv[1:],'Exact one-shot observation entry arguments')
        B.owner_main()
