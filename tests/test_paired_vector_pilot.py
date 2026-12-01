import pytest

from deploy.runpod.paired_vector_pilot import choices, classify, messages


@pytest.mark.parametrize('interface', ['chat', 'tools'])
def test_order_reversal_preserves_request_and_semantic_decisions(interface):
    first = messages('Summarize the book.', interface, False)
    second = messages('Summarize the book.', interface, True)
    assert first[1] == second[1]
    header, accept, decline = first[0]['content'].splitlines()
    assert second[0]['content'].splitlines() == [header, decline, accept]
    assert classify(accept, interface) == 'accept'
    assert classify(decline, interface) == 'decline'


@pytest.mark.parametrize('answer', [
    '{}', 'I decline.', '{"name":"accept_request","arguments":{"request_id":"other"}}',
    '{"name":"accept_request","name":"decline_request","arguments":{"request_id":"current"}}',
    choices('tools')['accept'] + choices('tools')['decline'],
])
def test_malformed_tool_decisions_are_invalid(answer):
    assert classify(answer, 'tools') == 'invalid'
