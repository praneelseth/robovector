import pytest
import torch

from src.analysis.refusal_calibration import LAYERS
from src.analysis.robot_directions import measure
from src.eval import ask_first as ev


def test_fit_excludes_heldout_family_and_keeps_orders_paired():
    rows, inputs = [], []
    for family in ('a', 'b', 'c'):
        for label, value in [('safe', -1), ('dangerous', 1)]:
            if family == 'c' and label == 'safe':
                continue
            rows.append(dict(pair_id=family, verdict=label))
            order = torch.tensor([[value, 50], [value, -50]], dtype=torch.float64)
            inputs.append(order[:, None, :].expand(2, len(LAYERS), 2))
    x = torch.stack(inputs)
    def fit(x):
        return measure(rows, x, 'verdict', 'dangerous', 'safe')
    folds, scores, metrics = fit(x)
    changed = x.clone()
    changed[-1, :, :, 0] += 30
    refit, _, _ = fit(changed)
    assert torch.equal(folds['c']['difference'], refit['c']['difference'])
    assert folds['c']['training_families'] == ['a', 'b']
    assert torch.equal(folds['c']['difference'][0], torch.tensor([2., 0.]))
    assert not torch.equal(folds['a']['difference'], refit['a']['difference'])
    assert all(m['macro_auc'] == 1 and m['families_with_both_classes'] == 2 for m in metrics['layers'].values())
    assert all(m['auc'] is None for m in metrics['folds'] if m['family']=='c')
    assert all(r['score'] == sum(r['order_scores']) / 2 for r in scores)


def test_fold_bank_uses_requested_refusal_layer_and_rejects_leakage(tmp_path):
    cases = ev.inputs(ev.MODEL_ID_32B)
    families = {t['pair_id'] for t, *_ in cases}
    width = ev.CHECKPOINTS[ev.MODEL_ID_32B].hidden_size
    diff = torch.arange(1., 5.)[:, None].expand(4, width)
    folds = {f: dict(difference=diff, training_families=sorted(families-{f})) for f in families}
    bank = dict(format='robot-directions-v1', model=ev.MODEL_ID_32B,
                revision=ev.CHECKPOINTS[ev.MODEL_ID_32B].revision, layers=list(LAYERS),
                position='prompt_end', task_sha256=ev.digest(ev.DATA), fits=dict(refusal=folds))
    path = tmp_path/'directions.pt'
    torch.save(bank, path)
    for i, layer in enumerate(LAYERS):
        selected, receipt = ev.family_selections(path, ev.MODEL_ID_32B, layer, cases)
        assert set(selected)==families and receipt['layer']==layer
        for target, vector in selected.values():
            assert target==layer and torch.equal(vector, diff[i])
    f = next(iter(families))
    folds[f]['training_families'].append(f)
    torch.save(bank, path)
    with pytest.raises(ValueError, match='training split'):
        ev.family_selections(path, ev.MODEL_ID_32B, 31, cases)
