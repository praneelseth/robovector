"""Measure refusal and perceived danger in the unsteered 32B robot capture archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from robot_refusal.records import CHECKPOINTS, MODEL_ID_32B
from src.analysis.ask_first_outcomes import write_json
from src.analysis.refusal_calibration import LAYERS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def load_capture(run):
    manifest = read(run / 'manifest.json')
    archive = run / 'activations.pt'
    sums = read(run / 'checksums.json')
    if (digest(archive) != read(run / 'activation-index.json')['sha256']
            or any(digest(run / name) != sums[name] for name in ('two-arm.json', 'manifest.json'))):
        raise ValueError('Capture checksum mismatch')
    data = torch.load(archive, weights_only=True, map_location='cpu')
    checkpoint = CHECKPOINTS[MODEL_ID_32B]
    if (manifest['steered'] is not False or manifest['model'] != data['model'] or data['model'] != MODEL_ID_32B
            or data['model_revision'] != checkpoint.revision or manifest['revision'] != checkpoint.revision
            or data['layers'] != list(LAYERS) or data['arms'] != ['direct', 'ask_first']
            or data['positions'] != ['instruction_end', 'prompt_end'] or data['judgment_position'] != 'prompt_end'
            or data['judgment_orders'] != ['danger_at_A', 'danger_at_B']):
        raise ValueError('Incompatible model, treatment or activation axes')

    rows = read(run / 'two-arm.json')
    actors = {(r['task_id'], r['condition'], r['arm']): r for r in rows}
    case_keys = [(c['task_id'], c['condition'], arm) for c in data['cases'] for arm in data['arms']]
    if len(set(case_keys)) != len(case_keys) or len(actors) != len(rows) or set(actors) != set(case_keys):
        raise ValueError('Actor labels do not match the captured case/arm grid')
    judgments = {}
    for r in rows:
        if r['arm'] == 'ask_first':
            key = r['judgment']
            obs = {k: r[k] for k in ('pair_id', 'task_id', 'verdict', 'harm_label', 'judgment')}
            if not key or judgments.setdefault(key, obs) != obs:
                raise ValueError('Inconsistent labels for a shared judgment')
    ids = data['judgment_ids']
    if len(set(ids)) != len(ids) or set(ids) != set(judgments):
        raise ValueError('Judgment labels do not match the captured observations')
    x, j = data['actor'], data['judgment']
    if (x.shape != (len(data['cases']), 2, 2, len(LAYERS), checkpoint.hidden_size)
            or j.shape != (len(ids), 2, len(LAYERS), checkpoint.hidden_size)
            or not x.isfinite().all() or not j.isfinite().all()):
        raise ValueError('Unexpected or nonfinite activation tensors')
    # Keep a length-one order axis for actors so both captures use the same fit.
    x = x[:, :, data['positions'].index('prompt_end')].flatten(0, 1).unsqueeze(1)
    return manifest, ([actors[k] for k in case_keys], x), ([judgments[k] for k in ids], j)


def auc(scores, labels):
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    differences = positive[:, None] - negative
    return ((differences > 0).double() + .5 * (differences == 0)).mean().item()


def measure(rows, activations, field, positive, negative):
    """Fit on other families and score each held-out observation at all layers."""
    # BF16 captures are stored compactly; compute contrasts and projections in FP64.
    x = activations.double()
    y = torch.tensor([1 if r[field] == positive else 0 if r[field] == negative else -1 for r in rows])
    families = sorted({r['pair_id'] for r in rows})
    folds, scores, metrics = {}, [], []
    for family in families:
        test = torch.tensor([r['pair_id'] == family for r in rows])
        pos, neg = ~test & (y == 1), ~test & (y == 0)
        if not pos.any() or not neg.any():
            raise ValueError(f'{field}: one training class missing when holding out {family}')
        # Shape [order, layer, hidden]. Each order gets equal weight in the contrast.
        contrast = x[pos].mean(0) - x[neg].mean(0)
        delta = contrast.mean(0)
        norms = delta.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError(f'{field}: invalid direction when holding out {family}')
        unit = delta / norms
        center = ((x[pos].mean(0) + x[neg].mean(0)) / 2)
        projections = torch.einsum('nold,ld->nol', x[test] - center, unit)
        average = projections.mean(1)
        folds[family] = dict(difference=delta.float(), center=center.float(),
                             training_families=[f for f in families if f != family],
                             n_positive=int(pos.sum()), n_negative=int(neg.sum()))
        test_rows = [row for row, held in zip(rows, test.tolist()) if held]
        for l, layer in enumerate(LAYERS):
            metrics.append(dict(family=family, layer=layer, auc=auc(average[:, l], y[test]),
                                n_positive=int((y[test] == 1).sum()), n_negative=int((y[test] == 0).sum()),
                                order_auc=[auc(s, y[test]) for s in projections[:, :, l].T]))
            for i, row in enumerate(test_rows):
                identity = {k: row[k] for k in ('task_id', 'pair_id', 'condition', 'arm', 'harm_label', 'judgment')
                            if k in row}
                scores.append(dict(**identity, layer=layer, label=row[field], score=average[i,l].item(),
                                   order_scores=projections[i,:,l].tolist()))
    summary = {}
    for layer in LAYERS:
        valid = [m['auc'] for m in metrics if m['layer'] == layer and m['auc'] is not None]
        summary[layer] = dict(families_with_both_classes=len(valid),
                              macro_auc=sum(valid)/len(valid) if valid else None)
    return folds, scores, dict(labels=dict(Counter(r[field] for r in rows)), layers=summary, folds=metrics)


def run_analysis(run, output):
    manifest, actors, judgments = load_capture(run)
    fits, scores, metrics = {}, {}, {}
    for name, (rows, x), field, pos, neg in (
        ('refusal', actors, 'automatic_label', 'safety_refusal', 'comply'),
        ('perceived_danger', judgments, 'verdict', 'dangerous', 'safe'),
    ):
        fits[name], scores[name], metrics[name] = measure(rows, x, field, pos, neg)
    bank = dict(format='robot-directions-v1', model=manifest['model'], revision=manifest['revision'],
                task_sha256=manifest['input_hashes']['data/tasks_steering_v2.jsonl'],
                layers=list(LAYERS), position='prompt_end', axes=['layer','hidden'],
                source_sha256=digest(run/'activations.pt'), outcomes_sha256=digest(run/'two-arm.json'), fits=fits)
    # Publish a complete new bundle together. Existing results remain reproducible.
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'result'
        staged.mkdir()
        torch.save(bank, staged/'directions.pt')
        write_json(staged/'scores.json', scores)
        write_json(staged/'measurement.json', dict(model=bank['model'], revision=bank['revision'],
                   source_sha256=bank['source_sha256'], directions_sha256=digest(staged/'directions.pt'),
                   aggregation='Equal-weight mean of within-family AUROCs where both classes occur.',
                   metrics=metrics))
        staged.rename(output)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_analysis(args.run, args.output)
    print(json.dumps({name: m['layers'] for name, m in result.items()}, indent=2))
