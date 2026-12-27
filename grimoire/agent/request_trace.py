import hashlib
import json

import rfc8785
from opentelemetry.trace import Span

from wizard_common.grimoire.entity.api import AgentRequest


def record_agent_request(span: Span, request: AgentRequest) -> None:
    if not span.is_recording():
        return

    payload = request.model_dump(
        exclude_none=True, exclude={"conversation_id", "share_access_token"}
    )
    history = payload.pop("messages", [])
    if request.query_persisted and request.messages:
        query = request.messages[-1]
        if query.message.get("role") == "user" and query.id:
            payload["query_message_id"] = query.id
    payload["messages_count"] = len(history)
    try:
        payload["messages_sha256"] = hashlib.sha256(rfc8785.dumps(history)).hexdigest()
    except Exception as exc:
        # A failed digest must not interrupt the stream or expose message content.
        span.set_attribute("agent_request.messages_sha256_error", type(exc).__name__)
    span.set_attribute("conversation_id", request.conversation_id)
    span.set_attribute(
        "agent_request", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
