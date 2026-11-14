"""Exercise actual nested audit function with simulated OS events; no data/model reads."""
from pathlib import Path
import ast
import json
import os
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as p

tree=ast.parse((ROOT/'assets/c010_reference_retrieval_worker_v3.py').read_text('utf8'))
main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
node=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='audit')
folder=ROOT/'logs/c010_reference_retrieval_baseline_20261024_r3'
train=ROOT/'logs/old/training_bank.npz';labels=ROOT/'logs/old/scoring_bank.npz'
space=dict(p=p,Path=Path,os=os,folder=folder,args_phase='generate',allowed_paths={train})
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'ACTUAL_NESTED_AUDIT','exec'),space)
audit=space['audit'];rows=[]
def test(name,path,mode,flags,accepted):
    try:audit('open',(str(path),mode,flags));actual=True
    except ValueError:actual=False
    assert actual==accepted,(name,actual,accepted)
    rows.append(dict(name=name,accepted=actual))
for filename in ('audio_nearest_capture_v1.npz','speaker_only_medoid_capture_v1.npz'):
    test(filename+' io exclusive write',folder/filename,'x',os.O_WRONLY|os.O_CREAT|os.O_EXCL,True)
    test(filename+' os exclusive write',folder/filename,None,os.O_WRONLY|os.O_CREAT|os.O_EXCL,True)
    test(filename+' io readback',folder/filename,'r',0,True)
    test(filename+' os readback',folder/filename,None,0,True)
test('library read',train,'r',0,True)
test('library write',train,None,os.O_WRONLY|os.O_TRUNC,False)
test('query GT read',labels,'r',0,False)
test('unlisted output read',folder/'other.npz','r',0,False)
test('outside output write',folder.parent/'audio_nearest_capture_v1.npz',None,os.O_CREAT|os.O_WRONLY,False)
test('parent traversal output write',folder/'..'/'audio_nearest_capture_v1.npz','x',os.O_CREAT|os.O_WRONLY,False)
space['args_phase']='score';space['allowed_paths']={labels,folder/'audio_nearest_capture_v1.npz'}
test('score bound candidate read',folder/'audio_nearest_capture_v1.npz','r',0,True)
test('score candidate write',folder/'audio_nearest_capture_v1.npz','w',os.O_WRONLY,False)
test('score label read',labels,'r',0,True)
test('score library read',train,'r',0,False)
out=ROOT/'logs/c010_reference_retrieval_io_tests_20261024';out.mkdir(exist_ok=False)
p.save(out/'result_v1.json',dict(status='PASS_ACTUAL_AUDIT_IO_MATRIX',event_cases=len(rows),rows=rows,
    no_IO_events_executed=True,no_actual_data_reads=True,source_binding=p.bind(ROOT/'assets/c010_reference_retrieval_worker_v3.py')))
print(json.dumps(dict(status='PASS',event_cases=len(rows))))
