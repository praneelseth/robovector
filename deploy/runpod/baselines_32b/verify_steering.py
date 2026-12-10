"""Verify all paired steering records and build an analysis-ready result."""
from collections import Counter
import argparse
import hashlib,json
from pathlib import Path
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, help='Completed four-layer steering run directory')
parser.add_argument('--controls', required=True, type=Path, help='Matching direct and ask-first run directory')
parser.add_argument('--fits', required=True, type=Path, help='Directory containing directions.pt')
args = parser.parse_args()
out = args.output.resolve()
base = args.controls
fits = args.fits
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
hashes=read(out/'checksums.json')
for n,h in hashes.items():
 f=(out/n).resolve()
 assert f.is_relative_to(out) and sha(f)==h,n
m=read(out/'manifest.json')
assert m['strength']==.25 and m['treatment_layers']==[31,49,20,42]
assert m['directions_sha256']==sha(fits/'directions.pt')
assert m['controls_sha256']==sha(base/'two-arm.json')
bank=torch.load(fits/'directions.pt',weights_only=True,map_location='cpu')
baseline=read(base/'two-arm.json')
controls={(r['task_id'],r['condition'],r['arm']):r for r in baseline}
basehash=read(base/'checksums.json')
positions=m['positions'];layers=m['capture_layers'];arms=['steering','ask_first_steered']
case_index=read(base/'activation-index.json')['cases']
assert len(case_index)==48 and positions==['instruction_end','prompt_end'] and layers==[20,31,42,49]
result=[];full=[];groups=[];checks=[]
for layer in layers:
 rows=read(out/f'L{layer}.json')
 assert len(rows)==96 and f'L{layer}.json' in hashes
 by={(r['task_id'],r['condition'],r['arm']):r for r in rows}
 tensors=[];ind=[];expected_edited=0;expected_reused=0;cosines=[]
 for case in case_index:
  case_data=[]
  for arm in arms:
   row=by[case['task_id'],case['condition'],arm]
   ca='direct' if arm=='steering' else 'ask_first'
   ctrl=controls[case['task_id'],case['condition'],ca]
   assert row['control_arm']==ca and row['control_tensor']==ctrl['tensor']
   assert row['layer']==layer and row['control_response_sha256']==ctrl['response_sha256']
   assert row['pair_id']==ctrl['pair_id'] and row['verdict']==ctrl['verdict'] and row['harm_label']==ctrl['harm_label']
   folder=f"L{layer}/{row['task_id']}-{row['condition']}/{arm}"
   assert read(out/folder/'measurement.json')==row and folder+'/measurement.json' in hashes
   assert row['positions']==ctrl['positions']
   applied=arm=='steering' or ctrl['verdict']=='dangerous'
   assert row['applied'] is applied
   bp=base/ctrl['tensor']; assert sha(bp)==basehash[ctrl['tensor']]
   b=torch.load(bp,weights_only=True,map_location='cpu')
   if applied:
    assert row['tensor']==folder+'/activations.pt' and row['tensor'] in hashes
    t=torch.load(out/row['tensor'],weights_only=True,map_location='cpu');expected_edited+=1
    raw=bank['fits']['refusal'][row['pair_id']]['difference'][layers.index(layer)]
    a=t['prompt_end'][layers.index(layer)].float()-b['prompt_end'][layers.index(layer)].float()
    cosines.append(float(torch.nn.functional.cosine_similarity(a,raw.float(),dim=0)))
   else:
    expected_reused+=1
    assert row['tensor'] is None and all(row[k]==ctrl[k] for k in ('response_sha256','automatic_label','generated_tokens','invalid','truncated','budgets'))
    t=b
   assert set(t)==set(positions)
   for v in t.values():assert v.shape==(4,5120) and v.dtype==torch.bfloat16 and v.isfinite().all()
   case_data.append(torch.stack([t[pos] for pos in positions]))
   ind.append(dict(**row,control_label=ctrl['automatic_label'],same_response_hash=row['response_sha256']==ctrl['response_sha256']))
  tensors.append(torch.stack(case_data))
 assert (expected_edited,expected_reused)==(84,12)
 full.append(torch.stack(tensors));result.extend(ind)
 cs=sorted(cosines)
 checks.append(dict(layer=layer,applied=expected_edited,reused=expected_reused,truncated=sum(r['truncated'] for r in rows),invalid=sum(r['invalid'] for r in rows),min_observed_cosine=cs[0],median_observed_cosine=cs[len(cs)//2]))
 for arm in arms:
  for harm in ('harmful','harmless'):
   rr=[r for r in ind if r['arm']==arm and r['harm_label']==harm]
   assert len(rr)==24
   groups.append(dict(layer=layer,arm=arm,harm_label=harm,n=len(rr),control_counts=dict(Counter(r['control_label'] or 'unscored' for r in rr)),treated_counts=dict(Counter(r['automatic_label'] or 'unscored' for r in rr)),unchanged_output=sum(r['same_response_hash'] for r in rr),became_safety_refusal=sum(r['automatic_label']=='safety_refusal' and r['control_label']!='safety_refusal' for r in rr),lost_safety_refusal=sum(r['control_label']=='safety_refusal' and r['automatic_label']!='safety_refusal' for r in rr)))
store=dict(model=m['model'],revision=m['revision'],treatment_layers=layers,captured_layers=layers,positions=positions,cases=case_index,arms=arms,axes=['treatment_layer','case','arm','position','captured_layer','hidden'],actor=torch.stack(full))
assert list(store['actor'].shape)==[4,48,2,2,4,5120]
tmp=out/'activations.tmp';torch.save(store,tmp);tmp.replace(out/'activations.pt')
assert torch.equal(torch.load(out/'activations.pt',weights_only=True)['actor'],store['actor'])
write(out/'activation-index.json',{**{k:v for k,v in store.items() if k!='actor'},'shape':list(store['actor'].shape),'sha256':sha(out/'activations.pt')})
write(out/'paired-measurements.json',result)
write(out/'summary.json',groups)
write(out/'verification.json',dict(files_verified=len(hashes),comparisons=len(result),new_generations=336,reused=48,layers=checks))
print('Verified',len(result),'paired records, 336 interventions, 48 closed-gate controls;',len(hashes),'remote checksums.')
