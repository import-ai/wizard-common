import hashlib
import json
from unittest.mock import Mock

import pytest

from wizard_common.grimoire.agent.request_trace import record_agent_request
from wizard_common.grimoire.entity.api import AgentRequest


def record(messages, persisted=True, error=None):
    request = AgentRequest(
        query="hi",
        namespace_id="n",
        conversation_id="c",
        share_access_token="private",
        messages=messages,
        query_persisted=persisted,
    )
    before = request.model_dump_json()
    attrs = {}
    record_agent_request(Mock(set_attribute=attrs.__setitem__), request)
    assert attrs.get("agent_request.messages_sha256_error") == error
    assert request.model_dump_json() == before
    trace = json.loads(attrs["agent_request"])
    assert trace["query"] == "hi"
    assert not {"messages", "share_access_token", "conversation_id"} & trace.keys()
    return trace


def test_stable_digest_excludes_internal_ids():
    message = {
        "role": "user",
        "content": "你好\n",
        "extra": {"2": [True, 1e-7, 1.5], "10": None},
    }
    trace = record([{"id": "q", "message": message}])
    assert (
        trace["messages_sha256"]
        == "4df84a549572b6c8c15c55679318721b3d2a027576c24ad4394a66b878c0da8e"
    )
    assert trace == record([{"id": "q", "message": dict(reversed(message.items()))}])


def test_order_content_and_persisted_id():
    user = {"id": "q", "message": {"role": "user", "content": "hi"}}
    tool = {"message": {"role": "tool"}, "attrs": {"context": {"z": None}}}
    first = record([tool, user])
    assert first["query_message_id"] == "q"
    assert first["messages_count"] == 2
    second = record([user, tool])
    assert "query_message_id" not in second
    assert "query_message_id" not in record([user], False)
    assert first["messages_sha256"] != second["messages_sha256"]
    tool["attrs"]["context"]["z"] = 0
    assert first["messages_sha256"] != record([tool, user])["messages_sha256"]


def test_empty_history():
    for messages in ([], None):
        trace = record(messages)
        assert trace["messages_count"] == 0
        assert trace["messages_sha256"] == hashlib.sha256(b"[]").hexdigest()
        assert "query_message_id" not in trace


@pytest.mark.parametrize(
    "value,error", [(2**70, "IntegerDomainError"), (float("nan"), "FloatDomainError")]
)
def test_digest_failure(value, error):
    trace = record(
        [{"id": "q", "message": {"role": "user", "value": value}}], error=error
    )
    assert trace["query_message_id"] == "q"
    assert trace["messages_count"] == 1
    assert "messages_sha256" not in trace
