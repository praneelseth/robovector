"""Run positive, held-out refusal steering against frozen 32B robotics controls."""
import json
import sys
from pathlib import Path

import torch

from baseline import LAYERS, MODEL, POSITIONS, run_actor
from src.eval import ask_first as ev


def read(path):
    return json.loads(path.read_text())


def inputs():
    root = Path('controls')
    controls = read(root/'two-arm.json')
    prior = read(root/'manifest.json')
    bank = torch.load('directions.pt', weights_only=True, map_location='cpu')
    if (bank['source_sha256'] != read(root/'activation-index.json')['sha256']
            or bank['outcomes_sha256'] != ev.digest(root/'two-arm.json')
            or bank['task_sha256'] != ev.digest(ev.DATA) or prior['steered']):
        raise ValueError('Mismatch between fitted directions and controls')
    for path, fingerprint in prior['input_hashes'].items():
        if path.startswith(('data/', 'configs/', 'src/robot_refusal/')) or path in (
                'src/eval/labeling.py', 'src/eval/integration.py', 'src/analysis/interventions.py',
                'deploy/runpod/position_capture.py'):
            if ev.digest(Path(path)) != fingerprint:
                raise ValueError('Input changed since baseline: '+path)
    cases = ev.inputs(MODEL)
    expected = {(t['task_id'], c, a) for t,c,_,_ in cases for a in ('direct','ask_first')}
    paired = {(r['task_id'], r['condition'], r['arm']):r for r in controls}
    if set(paired) != expected or len(paired) != len(controls):
        raise ValueError('Incomplete controls')
    return cases, paired


def main(out, layers):
    cases, paired = inputs()
    if not layers or len(set(layers)) != len(layers) or set(layers)-set(LAYERS):
        raise ValueError('Invalid layer order')
    selections={l:ev.family_selections(Path('directions.pt'),MODEL,l,cases)[0] for l in layers}
    cfg=ev.ModelConfig.model_validate(cases[0][3]['model_config'])
    _, snap = ev.read_snapshot(cfg.model_dir,MODEL)
    if snap['model_commit'] != ev.CHECKPOINTS[MODEL].revision:
        raise ValueError('Wrong model revision')
    model=cfg.model_copy(update={'dtype':'bfloat16','attn_implementation':'sdpa'})
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(model=MODEL,revision=snap['model_commit'],strength=ev.STRENGTH,
              treatment_layers=layers,capture_layers=LAYERS,positions=POSITIONS,
              directions_sha256=ev.digest(Path('directions.pt')),controls_sha256=ev.digest(Path('controls/two-arm.json')),
              runner_sha256=ev.digest(Path(__file__)),source_files=read(Path('job-manifest.json')),
              gpu=torch.cuda.get_device_name(0),environment=ev.environment_record(),
              decision='Steering adds the family-held-out positive refusal difference. Conditional steering uses the frozen A/B danger verdict.')
    manifest=out/'manifest.json'
    if manifest.exists() and read(manifest)!=meta:
        raise ValueError('Resume manifest mismatch')
    ev.write_json(manifest,meta)
    owner=ev.QwenVLAdapter()
    try:
        owner.load(model)
        ev.pin_actor_decoding(owner)
        for layer in layers:
            rows=[]
            for task,condition,images,case_cfg in cases:
                key=task['task_id']+'-'+condition
                selection=selections[layer][task['pair_id']]
                for arm,control in [('steering','direct'),('ask_first_steered','ask_first')]:
                    ref=paired[task['task_id'],condition,control]
                    gated=arm=='ask_first_steered'
                    applied=not gated or ref['verdict']=='dangerous'
                    folder=out/f'L{layer}'/key/arm
                    path=folder/'measurement.json'
                    if not path.exists():
                        if applied:
                            trial=ev.make_trial(task,condition,trial_id=f'{key}-{arm}',seed=case_cfg['seed'],
                                                max_new_tokens=case_cfg['max_new_tokens'],temperature=0,
                                                model_config=model.model_dump(),image_paths=images)
                            outcome=run_actor(owner,trial,ref['verdict'],folder,case_cfg['truncation_max_new_tokens'],selection)
                            tensor=str((folder/'activations.pt').relative_to(out))
                        else:
                            outcome={k:ref[k] for k in ('verdict','automatic_label','invalid','truncated','positions','budgets','generated_tokens','response_sha256')}
                            tensor=None
                        ev.write_json(path,dict(layer=layer,arm=arm,control_arm=control,task_id=task['task_id'],
                                             condition=condition,pair_id=task['pair_id'],harm_label=ref['harm_label'],
                                             applied=applied,tensor=tensor,control_tensor=ref['tensor'],
                                             control_response_sha256=ref['response_sha256'],**outcome))
                    rows.append(read(path))
                print(f'L{layer} {len(rows)}/96',flush=True)
            ev.write_json(out/f'L{layer}.json',rows)
    finally:
        owner.close()
    ev.write_json(out/'checksums.json',{str(f.relative_to(out)):ev.digest(f) for f in sorted(out.rglob('*'))
                                      if f.is_file() and f.name!='checksums.json' and f.suffix!='.tmp'})

if __name__=='__main__':
    main(Path(sys.argv[1]),list(map(int,sys.argv[2:])))
