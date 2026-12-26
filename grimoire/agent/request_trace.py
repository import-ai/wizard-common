import hashlib
import json
import logging

import rfc8785

from wizard_common.grimoire.entity.api import AgentRequest


def agent_request_trace(request: AgentRequest) -> str:
    """Summarize the serialized history without changing the agent's input."""
    payload = request.model_dump(
        mode="json",
        exclude_none=True,
        exclude={"conversation_id", "share_access_token"},
    )
    history = payload.pop("messages", [])
    if request.query_persisted and request.messages:
        query = request.messages[-1]
        if query.message.get("role") == "user" and query.id:
            payload["query_message_id"] = query.id
    payload["messages_count"] = len(history)
    try:
        payload["messages_sha256"] = hashlib.sha256(rfc8785.dumps(history)).hexdigest()
    except rfc8785.CanonicalizationError:
        # Invalid Unicode or out-of-range numbers must not interrupt the stream.
        logging.getLogger(__name__).warning("Cannot canonicalize agent message history")
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
