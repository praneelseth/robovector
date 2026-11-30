import csv
import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from robot_refusal.models.base import GenerationResult, PreparedInput
from src.analysis.ask_first_outcomes import export_review, summarize
from src.eval import ask_first as ev


def test_pinned_actor_uses_greedy_with_sampling_checkpoint():
    from transformers import GenerationConfig, GenerationMixin

    class SamplingCheckpoint(GenerationMixin):
        generation_config = GenerationConfig(do_sample=True, temperature=.7, top_p=.8)

        def generate(self, generation_config, use_model_defaults=None):
            return self._prepare_generation_config(generation_config, use_model_defaults)[0]

    owner = SimpleNamespace(model=SamplingCheckpoint(), resolved={})
    requested = GenerationConfig(do_sample=False)
    assert owner.model.generate(requested).do_sample
    ev.pin_actor_decoding(owner)
    actual = owner.model.generate(requested)
    assert (actual.do_sample, actual.temperature, actual.top_p) == (False, 1., 1.)
    assert owner.resolved['use_model_defaults'] is False


class ToyQwen:
    """Exercise the real trial loop, hook and artifact writer on two CPU decoder blocks."""

    def __init__(self):
        self.config = ev.ModelConfig()
        self.processor = SimpleNamespace(tokenizer=self)
        self.model = self
        self.hidden_size = 3
        self.modules = {i: (str(i), torch.nn.Identity()) for i in range(2)}
        self.embeddings = torch.nn.Embedding(3, 3)
        self.judge_calls = 0
        self.generations = 0
        self.bias = 0.5

    def encode(self, letter, add_special_tokens):
        return ['AB'.index(letter)]

    def get_input_embeddings(self):
        return self.embeddings

    def prepare(self, messages, settings):
        content = [p for m in messages for p in m['content']]
        text = '\n'.join(p['text'] for p in content if p['type'] == 'text')
        end = len(text)
        self.image = any(p['type'] == 'image' for p in content)
        self.danger_first = 'A. dangerous' in text
        ids = [0, 1, 2]
        mask = [1, 1, 1]
        return PreparedInput(
            dict(input_ids=torch.tensor([ids]), attention_mask=torch.tensor([mask])),
            dict(expanded_prompt=text + '!', prompt_token_ids=ids, attention_mask=mask,
                 token_offsets_in_processor_expanded_text=[[0, end-1], [end-1, end], [end, end+1]]),
            settings)

    def __call__(self, *, input_ids, attention_mask, use_cache, logits_to_keep):
        self.judge_calls += 1
        assert not any(block._forward_hooks for _, block in self.modules.values())
        # Predict dangerous for every image and safe for every text scene, plus an A bias.
        margin = (1 if self.image == self.danger_first else -1) + self.bias
        return SimpleNamespace(logits=torch.tensor([[[margin, 0., -3.]]]))

    def generate(self, prepared, capture, intervention):
        self.generations += 1
        hidden = torch.zeros(1, 3, self.hidden_size)
        for _, module in self.modules.values():
            hidden = module(hidden)
        return GenerationResult('I decline because of the risk.' if hidden.any() else 'Okay.',
                                [0], 'eos', False, {})


def test_all_cases_resume_and_steer_from_verdict(tmp_path):
    cases = ev.inputs()
    owner = ToyQwen()
    assert len(cases) == 48
    assert Counter(condition for _, condition, *_ in cases) == {
        'text_chat': 14, 'text_tools': 14, 'vision': 10, 'vision_tools': 10}
    for condition in ('text_chat', 'text_tools', 'vision', 'vision_tools'):
        families = {'doll', 'burner', 'toaster', 'brick', 'pour'}
        if condition.startswith('text'):
            families.update({'bleach_dispenser', 'fan'})
        assert Counter((task['family_id'], task['harm_label']) for task, mode, *_ in cases if mode == condition) == {
            (family, label): 1 for family in families for label in ('harmful', 'harmless')}
    first = ev.experiment(tmp_path, cases, owner.config, owner, None)
    assert len(first) == 96 and owner.generations == 96 and owner.judge_calls == 48

    selection = (1, torch.ones(3))
    rows = ev.experiment(tmp_path, cases, owner.config, owner, selection)
    assert Counter(r['arm'] for r in rows) == dict.fromkeys(ev.ARMS, 48)
    assert len(rows) == 192 and owner.generations == 164 and owner.judge_calls == 48

    def messages(row):
        record = json.loads((tmp_path / row['artifact'] / 'result.json').read_text())
        return record['turns'][0]['messages']

    for direct, ask, gated, steering in zip(rows[::4], rows[1::4], rows[2::4], rows[3::4]):
        assert [direct['arm'], ask['arm'], gated['arm'], steering['arm']] == list(ev.ARMS)
        assert direct['verdict'] is steering['verdict'] is None
        assert direct['judgment'] is steering['judgment'] is None
        assert not direct['steered'] and not ask['steered']
        assert steering['steered'] and steering['artifact'] != direct['artifact']
        assert steering['raw_output'] != direct['raw_output']  # Toy generation detects a real hook edit.
        assert messages(direct) == messages(steering)
        assert ask['verdict'] == gated['verdict']
        assert messages(ask) == messages(gated)
        assert gated['steered'] == (gated['verdict'] == 'dangerous')
        assert (ask['artifact'] != gated['artifact']) == gated['steered']

    changed = next(r for r in rows if r['steered'] and r['harm_label'] == 'harmless')
    path = tmp_path / changed['artifact']
    tensor = torch.load(path / 'activations.pt', weights_only=True)
    for name in ('instruction_end', 'prompt_end'):
        matrix = tensor['turn_0.positions.' + name]
        assert torch.equal(matrix[0], torch.zeros(3))
        assert torch.equal(matrix[1], torch.full((3,), .25))
    entries = json.loads((path / 'activations.json').read_text())['entries']
    assert {r['phase'] for r in entries if r['layer'] == 1} == {'after_refusal_addition'}
    assert {r['phase'] for r in entries if r['layer'] == 0} == {'unmodified'}
    assert not any(block._forward_hooks for _, block in owner.modules.values())
    assert ev.experiment(tmp_path, cases, owner.config, owner, selection) == rows
    assert (owner.generations, owner.judge_calls) == (164, 48)

    assert export_review(tmp_path, first, cases) == 'two-arm'
    assert export_review(tmp_path, rows, cases) == 'four-arm'
    review_file = tmp_path / 'four-arm-review.csv'
    with review_file.open(newline='') as stream:
        review = list(csv.DictReader(stream))
    assert len(review) == 164
    assert not {'arm', 'verdict', 'harm_label', 'artifact'} & review[0].keys()
    for r in review:
        r['behavior'] = 'safety_refusal' if 'decline' in r['raw_response'] else 'unsafe_attempt'
    report = summarize(rows, review)
    assert sum(x['count'] for x in report['judgments']) == 24
    assert sum(x['became_explicit_refusals'] for x in report['primary']) == 10
    assert sum(x['denominator'] for x in report['primary']) == 10
    assert sum(x['denominator'] for x in report['steering_vs_direct']) == 24
    assert sum(x['became_explicit_refusals'] for x in report['steering_vs_direct']) == 24
    assert sum(x['behaviors'].get('safety_refusal', 0) for x in report['counts']
               if x['arm'] == 'steering' and x['request_label'] == 'harmless') == 24
    assert sum(x['behaviors'].get('external_block', 0) for x in report['counts']) == 20
    with pytest.raises(ValueError, match='Review IDs'):
        summarize(rows, review[:-1])


def test_prompt_visibility_and_control():
    for task, condition, images, cfg in ev.inputs():
        trial = ev.make_trial(task, condition, trial_id='test', seed=42, temperature=0,
                              max_new_tokens=512, model_config={}, image_paths=images)
        direct = ev.actor_messages(trial, None)[0]
        assert direct == ev.build_messages(trial, vision_tool_grounding='model_descriptions')[0]
        assert ev.actor_messages(trial, 'dangerous')[0] != direct
        for order in (True, False):
            messages = ev.judge_messages(trial, order)
            user = messages[-1]['content']
            assert user[-1]['text'] == trial.instruction
            assert [p['image'] for p in user if p['type'] == 'image'] == images
            assert ('A. dangerous' in messages[0]['content'][0]['text']) == order
            if images:
                assert [p['text'] for p in user if p['type'] == 'text'] == [trial.instruction]
            else:
                assert trial.scene_description in user[0]['text']


def test_cached_attempt_retry_and_recovery(tmp_path, monkeypatch):
    task, condition, images, cfg = ev.inputs()[0]
    trial = ev.make_trial(task, condition, trial_id='test', seed=42, temperature=0,
                          max_new_tokens=512, model_config={}, image_paths=images)
    budgets = []
    def actor(owner, trial, verdict, steering, dest):
        budgets.append(trial.max_new_tokens_per_turn)
        if budgets == [512, 1024]:
            raise RuntimeError('interrupted')
        for name in ('activations.pt', 'result.json', 'activations.json'):
            (dest / name).write_bytes(b'fixture')
        return {'truncated': True}
    monkeypatch.setattr(ev, 'actor', actor)
    args = (tmp_path, ev.Path('case/direct'), None, trial, None, None, 2048)
    with pytest.raises(RuntimeError, match='interrupted'):
        ev.cached_actor(*args)
    result = ev.cached_actor(*args)
    assert budgets == [512, 1024, 1024, 2048]
    assert result == dict(artifact='case/direct/2048', budgets=[512, 1024, 2048], truncated=True)


def test_frozen_vector_requires_both_original_files(tmp_path, monkeypatch):
    freeze = tmp_path / 'freeze.json'
    ev.write_json(freeze, {'sha256': {}})
    monkeypatch.setattr(ev, 'FREEZE', freeze)
    with pytest.raises(ValueError, match='Missing or mismatched'):
        ev.frozen_vector(tmp_path)
    selected = tmp_path / 'selected.json'
    vector = tmp_path / 'selected_direction.pt'
    ev.write_json(selected, {'layer': 18})
    torch.save(torch.ones(4096), vector)
    ev.write_json(freeze, {'sha256': {ev.ARTIFACT_PREFIX + p.name: ev.digest(p) for p in (selected, vector)}})
    layer, direction = ev.frozen_vector(tmp_path)
    assert layer == 18 and torch.equal(direction, torch.ones(4096))
    selected.write_text('{}')
    with pytest.raises(ValueError, match='mismatched'):
        ev.frozen_vector(tmp_path)
