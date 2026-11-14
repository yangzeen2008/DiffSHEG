"""Exact opened training label metadata, separate identity from file binding.

No label parsing, model or update. A valid metadata row has four keys while
file_binding returns three; never compare the whole metadata row to a file ID.
"""
from utils.c010_es_owned_process import require,file_binding


def checked_training_binding(binding,source,*,actual_identity=None,verify_file=False):
    require(type(binding) is dict and set(binding)=={'path','bytes','sha256','identity'},'Exact four-field training label metadata')
    identity={k:source[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=source['noise_seed']
    require(binding['identity']==identity and (actual_identity is None or actual_identity==identity),'Exact source/label/actual condition identity')
    core={k:binding[k] for k in ('path','bytes','sha256')}
    require(type(core['path']) is str and type(core['bytes']) is int and 0<core['bytes']<=1<<20
        and type(core['sha256']) is str and len(core['sha256'])==64 and all(x in '0123456789abcdef' for x in core['sha256']),'Typed bounded label file identity')
    if verify_file:require(file_binding(core['path'])==core,'Exact three-field opened training label bytes')
    return core
