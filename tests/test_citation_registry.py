import json
import random

import pytest

from wizard_common.grimoire.agent.citation_registry import CitationRegistry
from wizard_common.grimoire.entity.api import MessageDto
from wizard_common.grimoire.entity.retrieval import Citation


def video(key, path):
    return Citation(
        id=key, title="Yoga", source="web", link="https://example.org/" + path
    )


def result(call, cite):
    return MessageDto.model_validate(
        {
            "message": {"role": "tool", "tool_call_id": call},
            "attrs": {"citations": [cite]},
        }
    )


def test_branch_high_water_mark_and_answer_scope():
    old = video("C42-old", "old")
    registry = CitationRegistry([result("old", old)])
    assert registry.resolve(old.id) is None
    assert registry.allocate(old).startswith("C43-")
    saved = registry.snapshot()
    other = CitationRegistry()
    other.restore(saved, [], resume=False)
    assert other.allocate(old).startswith("C44-")
    assert other.turn_id != registry.turn_id


def test_duplicates_are_idempotent_but_conflicts_stay_blocked_after_resume():
    a, b = video("C1-yoga", "a"), video("C1-yoga", "b")
    registry = CitationRegistry()
    registry.register("first", [a, a])
    assert registry.resolve(a.id) == a
    registry.register("second", [b, a])
    assert registry.resolve(a.id) is None
    restored = CitationRegistry()
    restored.restore(registry.snapshot(), [result("first", a)], resume=True)
    restored.register("third", [a])
    assert restored.resolve(a.id) is None


def test_restore_needs_both_the_saved_tool_and_the_saved_id():
    a, b = video("C1-yoga", "a"), video("C2-yoga", "b")
    registry = CitationRegistry()
    registry.register("first", [a])
    state = registry.snapshot()
    assert "example.org" not in json.dumps(state)
    for saved in (state, {**state, "version": 99}, {**state, "bindings": None}):
        restored = CitationRegistry()
        restored.restore(saved, [result("first", b), result("other", a)], resume=True)
        assert restored.resolve(a.id) is None
        assert restored.resolve(b.id) is None


@pytest.mark.parametrize("seed", range(10))
def test_random_search_resume_and_new_turn_sequences(seed):
    rng = random.Random(seed)
    registry = CitationRegistry()
    history, active, used = [], {}, set()
    for i in range(60):
        op = rng.choice(("search", "search", "resume", "resume", "fresh"))
        if op == "search":
            cite = video("", str(i))
            cite.id = registry.allocate(cite)
            assert cite.id not in used
            used.add(cite.id)
            history.append(result(str(i), cite))
            active[cite.id] = cite.link
            registry.register(str(i), [cite])
        else:
            saved = json.loads(json.dumps(registry.snapshot()))
            registry = CitationRegistry(history)
            registry.restore(saved, history, resume=op == "resume")
            if op == "fresh":
                active.clear()
            else:
                assert registry.turn_id == saved["turn_id"]
        for key in used:
            cite = registry.resolve(key)
            assert (cite.link if cite else None) == active.get(key)


def test_resource_identity_includes_namespace_and_does_not_grant_a_web_binding():
    resource = video("C2-video", "private").model_copy(
        update={"source": "private", "namespace_id": "one"}
    )
    registry = CitationRegistry()
    registry.register("first", [resource, resource])
    assert not registry.ambiguous_markers
    assert registry.resolve(resource.id) is None
    registry.register("second", [resource.model_copy(update={"namespace_id": "two"})])
    assert registry.ambiguous_markers == {"[[2]](C2-video)": "C2-video"}
    assert registry.resolve(resource.id) is None
