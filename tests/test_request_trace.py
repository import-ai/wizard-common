import hashlib
import json

from wizard_common.grimoire.agent.request_trace import agent_request_trace
from wizard_common.grimoire.entity.api import AgentRequest


def request(messages, persisted=True):
    return AgentRequest.model_validate(
        dict(
            query="你好\n",
            conversation_id="c",
            namespace_id="n",
            share_access_token="private",
            query_persisted=persisted,
            messages=messages,
        )
    )


def test_trace_summarizes_only_the_serialized_history():
    message = {
        "role": "user",
        "content": "你好\n",
        "extra": {"2": [True, 1e-7, 1.5], "10": None},
    }
    req = request([{"id": "q", "message": message}])
    before = req.model_dump()
    trace = json.loads(agent_request_trace(req))
    assert req.model_dump() == before
    assert before["messages"] == [{"message": message, "attrs": None}]
    assert trace == {
        "query": "你好\n",
        "namespace_id": "n",
        "query_persisted": True,
        "query_message_id": "q",
        "messages_count": 1,
        "messages_sha256": "4df84a549572b6c8c15c55679318721b3d2a027576c24ad4394a66b878c0da8e",
    }
    reordered = dict(reversed(list(message.items())))
    assert (
        json.loads(agent_request_trace(request([{"id": "q", "message": reordered}])))
        == trace
    )


def test_trace_keeps_message_order_and_ignores_unpersisted_ids():
    user = {"id": "q", "message": {"role": "user", "content": "hi"}}
    tool = {
        "id": "t",
        "message": {"role": "tool", "tool_call_id": "1"},
        "attrs": {"context": {"z": None}},
    }
    first = json.loads(agent_request_trace(request([tool, user])))
    assert first["query_message_id"] == "q"
    assert first["messages_count"] == 2
    second = json.loads(agent_request_trace(request([user, tool])))
    assert "query_message_id" not in second
    assert second["messages_sha256"] != first["messages_sha256"]
    assert "query_message_id" not in json.loads(
        agent_request_trace(request([user], False))
    )
    tool["attrs"]["context"]["z"] = 0
    assert (
        first["messages_sha256"]
        != json.loads(agent_request_trace(request([tool, user])))["messages_sha256"]
    )


def test_trace_empty_history():
    for messages in ([], None):
        trace = json.loads(agent_request_trace(request(messages)))
        assert trace["messages_count"] == 0
        assert trace["messages_sha256"] == hashlib.sha256(b"[]").hexdigest()
        assert "query_message_id" not in trace


def test_unsupported_numbers_do_not_expose_history_or_interrupt_the_request():
    trace = json.loads(
        agent_request_trace(request([{"message": {"role": "tool", "value": 2**70}}]))
    )
    assert trace["messages_count"] == 1
    assert "messages" not in trace
    assert "messages_sha256" not in trace
