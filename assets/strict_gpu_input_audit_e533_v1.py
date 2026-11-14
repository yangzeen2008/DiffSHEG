"""Install GPU denied-open policy before any scientific binding verification."""
from pathlib import Path
import os,sys
from assets.gpu_read_manifest_e532_v1 import partition


def install(plan,root,require):
    split=partition(plan)
    denied={str((root/path).resolve()).casefold() for path in split['GPU_denied_paths_preserved']}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'STRICT_GPU_NO_CHILD_OR_NETWORK')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=str(Path(os.fsdecode(args[0])).resolve()).casefold()
            require(path not in denied,'STRICT_GPU_DENIED_INPUT_OPEN')
    sys.addaudithook(audit)
    return split
