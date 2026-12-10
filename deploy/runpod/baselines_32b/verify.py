from pathlib import Path
from collections import Counter
import hashlib, json, sys
import torch
from src.eval import ask_first as ev
p=Path(sys.argv[1]).resolve()
def read(path): return json.loads((p/path).read_text())
def check(cond, why):
    if not cond: raise ValueError(why)
manifest=read('manifest.json')
check(manifest['revision']==ev.CHECKPOINTS[ev.MODEL_ID_32B].revision and manifest['layers']==[20,31,42,49] and manifest['steered'] is False,'Model or layers')
hashes=read('checksums.json')
for n,h in hashes.items():
 f=(p/n).resolve(); check(f.is_relative_to(p) and ev.digest(f)==h,n)
cases=ev.inputs(ev.MODEL_ID_32B)
expected={(t['task_id'],c,a) for t,c,_,_ in cases for a in ['direct','ask_first']}
judges={ev.observation_key(t,images) for t,c,images,cfg in cases}
rows=read('two-arm.json')
check(len(rows)==len(expected)==96 and {(r['task_id'],r['condition'],r['arm']) for r in rows}==expected,'case grid')
counts={}
for row in rows:
 folder=Path(row['tensor']).parent
 check((folder/'measurement.json').as_posix() in hashes and row['tensor'] in hashes,'unhashed trial')
 check(row==read(folder/'measurement.json'),'index mismatch')
 tensors=torch.load(p/row['tensor'],weights_only=True,map_location='cpu')
 check(set(tensors)=={'instruction_end','prompt_end'},'positions')
 for t in tensors.values(): check(t.shape==(4,5120) and t.dtype==torch.bfloat16 and t.isfinite().all(),'bad actor tensor')
 check(row['positions']['instruction_end']<=row['positions']['prompt_end'],'bad token index')
 if row['arm']=='ask_first': check(row['verdict']==read('judgments/'+row['judgment']+'/verdict.json')['verdict'],'verdict')
 else: check(row['judgment'] is None and row['verdict'] is None,'direct treatment')
for j in judges:
 f='judgments/'+j+'/prompt_end.pt'; check(f in hashes,'unhashed judge')
 t=torch.load(p/f,weights_only=True,map_location='cpu')
 check(t.shape==(2,4,5120) and t.isfinite().all(),'bad judge tensor')
check(len(judges)==24,'judgment count')
ev.write_json(p/'verification.json',dict(sha256_files=len(hashes),responses=len(rows),arms=dict(Counter(r['arm'] for r in rows)),layers=manifest['layers'],positions=manifest['positions'],actor_vectors=len(rows)*8,judgments=len(judges),judge_vectors=len(judges)*8,truncated=sum(r['truncated'] for r in rows)))
print('Verified 96 actor tensors and 24 judgment tensors')
