"""Read the local venv launcher's actual parent chain without any model import."""
from pathlib import Path
import json,os,subprocess
ROOT=Path(__file__).absolute().parents[1]
program="import os,json,psutil; p=psutil.Process(); print(json.dumps(dict(pid=os.getpid(),ppid=os.getppid(),ancestors=[dict(pid=x.pid,name=x.name()) for x in p.parents()[:4]],owner=os.environ.get('DIFFSHEG_CPU_OWNER_PID'),cuda_value=os.environ.get('CUDA_VISIBLE_DEVICES'),cuda_key_present='CUDA_VISIBLE_DEVICES' in os.environ)))"
command=[str(ROOT/'.venv/Scripts/python.exe'),'-I','-B','-c',program]
env=dict(os.environ,DIFFSHEG_CPU_OWNER_PID=str(os.getpid()),CUDA_VISIBLE_DEVICES='')
result=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
report=dict(parent_pid=os.getpid(),command=command,returncode=result.returncode,stdout=result.stdout.decode('utf8'),stderr=result.stderr.decode('utf8'),model_calls=0,cuda_calls=0)
with (ROOT/'logs/e259_python_start_chain_observation_v1.json').open('xb') as f:f.write((json.dumps(report,sort_keys=True)+'\n').encode('utf8'))
print(json.dumps(report))
