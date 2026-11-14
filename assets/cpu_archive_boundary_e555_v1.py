"""Production CPU archive policy: immutable inputs and one exclusive new output."""
from pathlib import Path
import os,sys


def install(root,input_bindings,output_path,blocked_parameter_paths,require,readback=False):
    root=Path(root).resolve();output=Path(output_path).resolve()
    require(output.parent.is_dir() and (output.is_file() if readback else not output.exists()) and output.suffix.lower()=='.npz','One declared scientific output archive at required creation/readback state')
    require(output.is_relative_to(root/'logs'),'Declared output remains in workspace logs')
    inputs={str((root/b['path']).resolve()).casefold() for b in input_bindings}
    forbidden={str((root/p).resolve()).casefold() for p in blocked_parameter_paths}
    target=str(output).casefold()
    require(target not in inputs and target not in forbidden,'Output is not a scientific input or parameter material')
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'CPU_ARCHIVE_NO_CHILD_OR_NETWORK')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();key=str(path).casefold()
            require(key not in forbidden,'CPU_ARCHIVE_PARAMETER_READ_DENIED')
            if path.suffix.lower() in ('.npz','.npy','.bin','.tar','.pth','.pt','.ckpt','.safetensors'):
                flags=args[2];writing=bool(flags&(os.O_WRONLY|os.O_RDWR))
                if writing:
                    require(not readback and key==target and flags&os.O_CREAT and flags&os.O_EXCL and not path.exists(),'CPU_ARCHIVE_EXCLUSIVE_OUTPUT_ONLY')
                else:require(key in inputs or key==target and path.is_file(),'CPU_ARCHIVE_INPUT_OR_OWN_OUTPUT_ONLY')
    sys.addaudithook(audit)
    return dict(input_count=len(inputs),declared_output_path=output.relative_to(root).as_posix(),inputs_write_denied=True,
        output_creation='exclusive once',own_output_integrity_read_allowed=True)
