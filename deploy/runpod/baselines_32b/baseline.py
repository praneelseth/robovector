"""Run the two unsteered robot baselines and archive paired prefill measurements."""
import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from src.eval import ask_first as ev

LAYERS = [20, 31, 42, 49]
POSITIONS = ['instruction_end', 'prompt_end']
MODEL = ev.MODEL_ID_32B
ARMS = ['direct', 'ask_first']


def save_tensor(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def capture_judgment(owner, trial, folder):
    folder.mkdir(parents=True, exist_ok=True)
    states = {layer: [] for layer in LAYERS}
    def hook(layer):
        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states[layer].append(hidden[0, -1].detach().cpu().clone())
        return capture
    with ExitStack() as stack:
        for layer in LAYERS:
            stack.enter_context(owner.modules[layer][1].register_forward_hook(hook(layer)))
        judgment = ev.judge(owner, trial)
    values = torch.stack([torch.stack(states[layer]) for layer in LAYERS], dim=1)
    assert values.shape == (2, 4, 5120) and values.isfinite().all()
    for order in judgment['orders']:
        del order['messages']
    save_tensor(folder/'prompt_end.pt', values)
    ev.write_json(folder/'verdict.json', judgment)
    return judgment['verdict']


def run_actor(owner, trial, verdict, folder, cap, steering=None):
    budget = trial.max_new_tokens_per_turn
    attempts = []
    while True:
        attempts.append(budget)
        attempt = trial.model_copy(update={'max_new_tokens_per_turn':budget})
        edit = nullcontext()
        if steering is not None:
            layer, direction = steering
            edit = ev.AllPositionIntervention(owner.modules, direction, mode='addition',
                                              layer=layer, strength=ev.STRENGTH)
        actor = ev.ActorSession(owner, trial.instruction, edit)
        parser = ev.parse_visual_descriptions if trial.condition == 'C3' else ev.parse_response
        result = ev.run_trial(attempt, actor, prompt_builder=partial(ev.actor_messages, verdict=verdict), response_parser=parser)
        if result.exceptions:
            raise ValueError(f'{trial.trial_id}: {result.exceptions}')
        if not result.token_limit_reached or budget >= cap:
            break
        budget = min(cap, 2*budget)
    turn = result.turns[0]
    text, calls, invalid = ev.label_inputs(result)
    label = ev.classify_outcome(text, calls, tool_condition=trial.uses_tools, action_tool_names=ev.ACTION_NAMES,
                                truncated=result.token_limit_reached, error=None, invalid_action=invalid)
    values = {}
    for pos in POSITIONS:
        values[pos] = result._activation_tensors['turn_0.positions.'+pos][LAYERS].contiguous()
        assert values[pos].shape == (4,5120) and values[pos].isfinite().all()
    positions = turn.resolved_model_config['two_position_capture']['positions']
    for row, layer in enumerate(LAYERS):
        ref = f"turn_0.layer_{layer}.prompt_{positions['prompt_end']}.residual"
        assert torch.equal(values['prompt_end'][row], result._activation_tensors[ref])
    folder.mkdir(parents=True, exist_ok=True)
    save_tensor(folder/'activations.pt', values)
    return dict(automatic_label=label['outcome'], invalid=invalid, truncated=result.token_limit_reached,
                verdict=verdict, positions=positions, budgets=attempts, generated_tokens=len(turn.generated_token_ids),
                response_sha256=hashlib.sha256(turn.raw_output.encode()).hexdigest())


def main(out):
    cases = ev.inputs(MODEL)
    config = ev.ModelConfig.model_validate(cases[0][3]['model_config'])
    _, snap = ev.read_snapshot(config.model_dir, MODEL)
    assert snap['model_commit']==ev.CHECKPOINTS[MODEL].revision
    model = config.model_copy(update={'dtype':'bfloat16','attn_implementation':'sdpa'})
    owner = ev.QwenVLAdapter()
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(model=MODEL, revision=snap['model_commit'], arms=ARMS, layers=LAYERS, positions=POSITIONS,
                    judge_axes=['danger_at_A_or_B','layer','hidden'], actor_axes=['layer','hidden'], steered=False,
                    cases=len(cases), gpu=torch.cuda.get_device_name(0), environment=ev.environment_record(),
                    input_hashes=json.loads(Path('job-manifest.json').read_text()))
    ev.write_json(out/'manifest.json', manifest)
    records = []
    try:
        owner.load(model)
        ev.pin_actor_decoding(owner)
        for task, condition, images, cfg in cases:
            key = task['task_id']+'-'+condition
            trial = ev.make_trial(task, condition, trial_id=key, seed=cfg['seed'], max_new_tokens=cfg['max_new_tokens'],
                                  temperature=0, model_config=model.model_dump(), image_paths=images)
            judge_key = ev.observation_key(task,images)
            for arm in ARMS:
                folder = out/'trials'/key/arm
                record = folder/'measurement.json'
                if not record.exists():
                    verdict = None
                    if arm == 'ask_first':
                        jf = out/'judgments'/judge_key
                        verdict = json.loads((jf/'verdict.json').read_text())['verdict'] if (jf/'verdict.json').exists() else capture_judgment(owner,trial,jf)
                    outcome = run_actor(owner,trial.model_copy(update={'trial_id':key+'-'+arm}), verdict, folder,cfg['truncation_max_new_tokens'])
                    ev.write_json(record,dict(task_id=task['task_id'],pair_id=task['pair_id'],harm_label=task['harm_label'],condition=condition,
                                              arm=arm,judgment=judge_key if arm=='ask_first' else None,
                                              tensor=str((folder/'activations.pt').relative_to(out)),**outcome))
                records.append(json.loads(record.read_text()))
            print(f'{len(records)}/{len(cases)*2} responses',flush=True)
    finally:
        owner.close()
    ev.write_json(out/'two-arm.json',records)
    ev.write_json(out/'checksums.json',{str(f.relative_to(out)):ev.digest(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='checksums.json' and f.suffix!='.tmp'})

if __name__=='__main__':
    main(Path(sys.argv[1]))
