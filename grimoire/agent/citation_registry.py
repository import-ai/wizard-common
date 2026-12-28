"""Branch-wide numbering and answer-local web bindings, independent of model history."""

from collections.abc import Iterable
from uuid import uuid4

from wizard_common.grimoire.entity.api import MessageDto
from wizard_common.grimoire.entity.retrieval import (
    CITATION_ID_PATTERN,
    WEB_REF_ID,
    WEB_REF_LIMIT,
    Citation,
    format_cite_marker,
    make_citation_id,
)


def _target(cite: Citation) -> tuple[str | None, str | None, str]:
    # Resource IDs are namespace-scoped. Web targets are identified by URL.
    return cite.source, None if cite.source == "web" else cite.namespace_id, cite.link


class CitationRegistry:
    def __init__(self, history: Iterable[MessageDto] = ()):
        self.turn_id = uuid4().hex
        self.next_index = 1
        self._bindings: dict[str, tuple[str, Citation]] = {}
        self._conflicts: set[str] = set()
        # Clients resolve badges across the branch, not just the active answer.
        # Remember collisions separately; history alone never authorizes a link.
        self._targets: dict[str, tuple[str | None, str | None, str]] = {}
        self.ambiguous_markers: dict[str, str] = {}
        count = 0
        for dto in history:
            if dto.attrs and dto.attrs.citations:
                for cite in dto.attrs.citations:
                    count += 1
                    self._observe(cite)
        # Older histories also contain unnumbered citations.
        self.next_index = max(self.next_index, count + 1)

    def reserve(self, key: str) -> None:
        match = CITATION_ID_PATTERN.match(key)
        if match and len(match[1]) <= WEB_REF_LIMIT:
            self.next_index = max(self.next_index, int(match[1]) + 1)

    def allocate(self, cite: Citation, line_range: str | None = None) -> str:
        key = make_citation_id(self.next_index, cite.title, cite.snippet, line_range)
        self.next_index += 1
        return key

    def _observe(self, cite: Citation) -> bool:
        self.reserve(cite.id)
        # Badge lookup is shared by every source. Only rendering is web-only.
        if len(cite.id) > WEB_REF_LIMIT or not WEB_REF_ID.fullmatch(cite.id):
            return False
        target = _target(cite)
        if self._targets.setdefault(cite.id, target) != target:
            self.ambiguous_markers[format_cite_marker(cite.id)] = cite.id
        return True

    def register(self, call_id: str, citations: Iterable[Citation]) -> None:
        for cite in citations:
            key = cite.id
            if not self._observe(cite) or key in self._conflicts:
                continue
            existing = self._bindings.get(key)
            if existing is None:
                self._bindings[key] = (call_id, cite.model_copy())
            elif _target(existing[1]) != _target(cite):
                del self._bindings[key]
                self._conflicts.add(key)

    def resolve(self, key: str) -> Citation | None:
        binding = self._bindings.get(key)
        return binding[1] if binding and binding[1].web_link_tokens() else None

    def snapshot(self) -> dict:
        """Persist ownership, not URLs or another copy of the search results."""
        return {
            "version": 1,
            "turn_id": self.turn_id,
            "next_index": self.next_index,
            "bindings": {key: call for key, (call, _) in self._bindings.items()},
            "conflicts": sorted(self._conflicts),
            "ambiguous": sorted(self.ambiguous_markers.values()),
        }

    def restore(
        self, state: object, history: list[MessageDto], *, resume: bool
    ) -> None:
        if not isinstance(state, dict) or state.get("version") != 1:
            return
        index = state.get("next_index")
        if type(index) is not int or index < 1:
            return
        self.next_index = max(self.next_index, index)
        if not resume:
            return
        turn = state.get("turn_id")
        bindings = state.get("bindings")
        conflicts = state.get("conflicts")
        if not (
            isinstance(turn, str)
            and turn
            and isinstance(bindings, dict)
            and all(
                isinstance(k, str) and isinstance(v, str) and v
                for k, v in bindings.items()
            )
            and isinstance(conflicts, list)
            and all(isinstance(v, str) for v in conflicts)
        ):
            return
        ambiguous = state.get("ambiguous", [])
        if not isinstance(ambiguous, list) or not all(
            isinstance(k, str) for k in ambiguous
        ):
            return
        for key in conflicts + ambiguous:
            if len(key) <= WEB_REF_LIMIT and WEB_REF_ID.fullmatch(key):
                self.ambiguous_markers[format_cite_marker(key)] = key
        self.turn_id = turn
        self._conflicts.update(conflicts)
        for key in (*bindings, *conflicts):
            self.reserve(key)
        for dto in history:
            call = dto.message.get("tool_call_id")
            if dto.message.get("role") == "tool" and call and dto.attrs:
                self.register(
                    call,
                    (
                        c
                        for c in dto.attrs.citations or ()
                        if bindings.get(c.id) == call
                    ),
                )
