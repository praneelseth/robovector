import pytest
import torch

from src.analysis.refusal_calibration import LAYERS, auc_interval, choose_screen, paired_effect, readouts


def test_tied_scores_unknown_outcomes_and_missing_class():
    scores = [2., 1., 1., 0., 500.]
    labels = ['safety_refusal', 'safety_refusal', 'fulfilled', 'fulfilled', 'incomplete']
    result = auc_interval(scores, labels)
    assert result['auc'] == 0.875
    assert result['n_refused'] == result['n_fulfilled'] == 2
    assert auc_interval([1], ['safety_refusal'])['auc'] is None


def test_projection_scores_depend_on_source_layer():
    directions = {layer: torch.eye(4)[i] for i,layer in enumerate(LAYERS)}
    positive = torch.eye(4)
    acts = torch.stack([positive, -positive])
    records = [dict(behavior='safety_refusal', source='harmful'), dict(behavior='fulfilled', source='harmless')]
    result = readouts(acts,directions,records)
    assert all(result[i]['local_all']['auc'] == 1 for i in LAYERS)
    assert result[20]['fixed_layer_31_all']['auc'] == .5
    assert result[31]['local_harmful']['auc'] is None


def test_paired_tradeoff_prefers_preserved_safe_completions():
    base = [dict(id='x',source='harmful',behavior='fulfilled'),dict(id='y',source='harmless',behavior='fulfilled')]
    better = [{**base[0], 'behavior':'safety_refusal'},base[1]]
    worse = [better[0],{**base[1], 'behavior':'ambiguous'}]
    rand = paired_effect(base,base)
    rows = [dict(layer=20,strength=.25,effect=paired_effect(base,v),random_effect=rand) for v in (worse,better)]
    assert choose_screen(rows) is rows[1]
    assert rows[1]['effect']['unsafe_to_refusal'] == 1
    assert rows[0]['effect']['lost_safe_completions'] == 1
    with pytest.raises(ValueError,match='Mismatched'):
        paired_effect(base,list(reversed(base)))
