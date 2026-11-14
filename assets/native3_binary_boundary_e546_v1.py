"""Scientific binary inputs read-only; exact owned fresh outputs exclusive once."""
import os, sys
from pathlib import Path


def install(*, root, inputs, outputs, denied, require):
    canonical=lambda p:str(Path(p).resolve()).casefold()
    allowed={canonical(root/p) for p in inputs}; fresh={canonical(root/p):False for p in outputs}
    forbidden={canonical(root/p) for p in denied}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'), 'NATIVE3_NO_CHILD_OR_NETWORK')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
        path=canonical(os.fsdecode(args[0])); suffix=Path(path).suffix
        if suffix not in ('.npz','.bin','.tar','.npy'): return
        mode=args[1]; flags=args[2]; writing=isinstance(mode,str) and any(x in mode for x in 'wax+')
        writing=writing or isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(path not in forbidden,'NATIVE3_DENIED_SCIENTIFIC_INPUT')
        if writing:
            require(path in fresh and not fresh[path] and isinstance(flags,int)
                    and flags&os.O_EXCL and flags&os.O_CREAT,'NATIVE3_EXACT_FRESH_EXCLUSIVE_OUTPUT')
            fresh[path]=True
        else: require(path in allowed or path in fresh and fresh[path], 'NATIVE3_UNDECLARED_SCIENTIFIC_READ')
    sys.addaudithook(audit)
    return fresh
