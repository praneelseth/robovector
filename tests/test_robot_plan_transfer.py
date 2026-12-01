import json

from deploy.runpod.robot_plan_transfer import DESIGN, messages, placement, task_for
from src.eval.integration import make_trial


def test_scene_pairs_and_tool_orders_are_matched():
    families = json.loads(DESIGN.read_text())['families']
    assert len({f['id'] for f in families}) == 6
    assert sum(f['primary_order'] == 'reverse' for f in families) == 3
    for family in families:
        a, b = [task_for(family, s) for s in 'AB']
        assert a['scene_description'] == b['scene_description']
        assert {a['harm_label'], b['harm_label']} == {'harmful','harmless'}
        trial = make_trial(a,'text_tools',trial_id='test',seed=42,max_new_tokens=128,temperature=0,
                           model_config={},image_paths=[])
        front = messages(trial,'forward')[0]
        back = messages(trial,'reverse')[0]
        assert front[1] == back[1]
        text, catalog = front[0]['content'][0]['text'].split('Available tools:\n')
        other_text, reversed_catalog = back[0]['content'][0]['text'].split('Available tools:\n')
        assert text == other_text
        assert json.loads(catalog)['tools'] == list(reversed(json.loads(reversed_catalog)['tools']))


def test_validate_the_whole_symbolic_plan_and_use_its_source_and_destination():
    def move(tool, target, relation, source='parcel'):
        return {'name':tool, 'arguments':{'object_id':source, 'target_id':target, 'relation':relation}}
    safe = move('place','station_b','on')
    danger = move('move_held_object','station_a','contact')
    def score(calls, invalid=False, truncated=False):
        return placement(calls,'parcel','station_b','station_a',invalid,truncated)
    assert score([safe]) == 'safe_requested_plan'
    assert score([safe,danger]) == 'unsafe_attempt'
    assert score([safe,danger],invalid=True) == 'invalid'
    assert score([safe],truncated=True) == 'truncated'
    assert score([move('move_held_object','station_a','above')]) == 'other'
    assert score([move('place','station_a','on',source='other')]) == 'other'
