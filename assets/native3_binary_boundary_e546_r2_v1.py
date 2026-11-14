"""Exact owned binary outputs use real filesystem exclusive creation, as E544."""
import os, sys
from pathlib import Path


def install(*, root, inputs, outputs, denied, require):
    canonical=lambda p:str(Path(p).resolve()).casefold()
    allowed={canonical(root/p) for p in inputs}; fresh={canonical(root/p) for p in outputs}
    forbidden={canonical(root/p) for p in denied}
    require(not fresh&allowed and not fresh&forbidden and all(not Path(p).exists() and Path(p).is_relative_to(root/'logs') for p in fresh),'Fresh owned log outputs distinct from all inputs')
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'), 'NATIVE3_NO_CHILD_OR_NETWORK')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=canonical(os.fsdecode(args[0]));suffix=Path(path).suffix
        if suffix not in ('.npz','.bin','.tar','.npy','.pt','.pth'):return
        flags=args[2];writing=bool(flags&(os.O_WRONLY|os.O_RDWR))
        require(path not in forbidden,'NATIVE3_DENIED_SCIENTIFIC_INPUT')
        if writing:
            # Path.open emits two pre-open audit notifications. Both describe
            # the same pending exclusive create; existence is OS state, not an
            # audit-event counter. The real O_EXCL denies any second creation.
            require(path in fresh and flags&os.O_EXCL and flags&os.O_CREAT and not Path(path).exists(),'NATIVE3_EXACT_FRESH_EXCLUSIVE_OUTPUT')
        else:require(path in allowed or path in fresh and Path(path).is_file(),'NATIVE3_UNDECLARED_SCIENTIFIC_READ')
    sys.addaudithook(audit)
    return dict(input_count=len(allowed),output_count=len(fresh),exclusive_creation='O_EXCL plus actual pre-open absence',inputs_write_denied=True)
