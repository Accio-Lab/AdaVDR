import json

from adavdr.rewards.evidence import create_scoring_messages


CLUES = [{"id": "E1", "name": "FIFA Women's World Cup Trophy", "type": "entity"}]


def _messages(tool_name="image_search"):
    return create_scoring_messages(
        question="What material is used in the trophy's base?",
        answer="",
        clues=CLUES,
        turn=1,
        context=[],
        assistant='{"query":"FIFA Women World Cup trophy"}',
        observation={"title": "FIFA Women's World Cup Trophy begins its global tour"},
        tool_name=tool_name,
    )


def test_image_search_scores_entity_identity_not_downstream_attribute():
    messages = _messages()
    system = messages[0]["content"]
    payload = json.loads(messages[1]["content"].split("\nReturn exactly:", 1)[0])
    assert "identifies a listed entity" in system
    assert "material" in system
    assert "question is context only" in system
    assert "question" not in payload
    assert payload["background_question_do_not_score"].startswith("What material")
    assert payload["evaluation_scope"].startswith("Identify a listed visual entity")


def test_query_intent_is_never_evidence_and_scope_is_tool_specific():
    image_system = _messages("image_search")[0]["content"]
    web_system = _messages("web_search")[0]["content"]
    assert "well-phrased query is not evidence" in image_system
    assert "Use only current_tool_call and current_tool_result as evidence" in image_system
    assert "question is context only" not in web_system
