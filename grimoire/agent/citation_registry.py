"""Branch-wide numbering and answer-local web bindings, independent of model history."""

from collections.abc import Iterable
from uuid import uuid4

from wizard_common.grimoire.entity.api import MessageDto
from wizard_common.grimoire.entity.retrieval import (
    CITATION_ID_PATTERN,
    WEB_REF_LIMIT,
    Citation,
    make_citation_id,
)


class CitationRegistry:
    def __init__(self, history: Iterable[MessageDto] = ()):
        self.turn_id = uuid4().hex
        self.next_index = 1
        self._bindings: dict[str, tuple[str, Citation]] = {}
        self._conflicts: set[str] = set()
        count = 0
        for dto in history:
            if dto.attrs and dto.attrs.citations:
                for cite in dto.attrs.citations:
                    count += 1
                    self.reserve(cite.id)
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

    def register(self, call_id: str, citations: Iterable[Citation]) -> None:
        for cite in citations:
            key = cite.id
            self.reserve(key)
            if not cite.web_link_tokens() or key in self._conflicts:
                continue
            existing = self._bindings.get(key)
            if existing is None:
                self._bindings[key] = (call_id, cite.model_copy())
            elif existing[1].link != cite.link:
                del self._bindings[key]
                self._conflicts.add(key)

    def resolve(self, key: str) -> Citation | None:
        binding = self._bindings.get(key)
        return binding[1] if binding else None

    def snapshot(self) -> dict:
        """Persist ownership, not URLs or another copy of the search results."""
        return {
            "version": 1,
            "turn_id": self.turn_id,
            "next_index": self.next_index,
            "bindings": {key: call for key, (call, _) in self._bindings.items()},
            "conflicts": sorted(self._conflicts),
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
