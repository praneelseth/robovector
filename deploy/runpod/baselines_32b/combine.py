"""Stack verified individual captures into one indexed PyTorch file."""
import json,sys,torch
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1])
def load(n):return json.loads((p/n).read_text())
assert load('verification.json')['responses']==96
rows=load('two-arm.json')
manifest=load('manifest.json')
positions=manifest['positions']
arms=manifest['arms']
keys=list(dict.fromkeys((r['task_id'],r['condition']) for r in rows))
index={(r['task_id'],r['condition'],r['arm']):r for r in rows}
data=[]
for task,condition in keys:
    pair=[]
    for arm in arms:
        t=torch.load(p/index[task,condition,arm]['tensor'],weights_only=True,map_location='cpu')
        pair.append(torch.stack([t[pos] for pos in positions]))
    data.append(torch.stack(pair))
judges=sorted({r['judgment'] for r in rows if r['judgment']})
blob=dict(model=manifest['model'],model_revision=manifest['revision'],layers=manifest['layers'],positions=positions,
          arms=arms,cases=[dict(task_id=t,condition=c) for t,c in keys],
          actor_axes=['case','arm','position','layer','hidden'],actor=torch.stack(data),
          judgment_ids=judges,judgment_position='prompt_end',judgment_orders=['danger_at_A','danger_at_B'],
          judgment_axes=['observation','order','layer','hidden'],
          judgment=torch.stack([torch.load(p/'judgments'/j/'prompt_end.pt',weights_only=True) for j in judges]))
assert list(blob['actor'].shape)==[48,2,2,4,5120] and list(blob['judgment'].shape)==[24,2,4,5120]
path=p/'activations.pt'
torch.save(blob,path)
reloaded=torch.load(path,weights_only=True,map_location='cpu')
assert torch.equal(blob['actor'],reloaded['actor']) and torch.equal(blob['judgment'],reloaded['judgment'])
import hashlib
meta=dict(actor_shape=list(blob['actor'].shape),judgment_shape=list(blob['judgment'].shape),dtype=str(blob['actor'].dtype),file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),actor_axes=blob['actor_axes'],judgment_axes=blob['judgment_axes'],arms=arms,positions=positions,layers=manifest['layers'],cases=blob['cases'],judgment_ids=judges)
(p/'activation-index.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta['actor_shape'],meta['judgment_shape'],meta['sha256'],path.stat().st_size)
