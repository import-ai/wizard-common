"""Resolve reserved web references without interpreting surrounding Markdown."""

import re
from collections.abc import Iterator
from urllib.parse import urlsplit

from wizard_common.grimoire.agent.citation_registry import CitationRegistry
from wizard_common.grimoire.entity.api import (
    ChatBaseResponse,
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import (
    WEB_REF_ID,
    WEB_REF_LIMIT,
    WEB_REF_PREFIX,
    WEB_REF_SUFFIX,
    Citation,
)

_TOKEN_START = re.compile(r"[{\[]")
_BOUNDARY = re.compile(r"[{}\r\n]")
_BODY = re.compile(r"(" + WEB_REF_ID.pattern + r"):([TU])")
_FRAGMENT = re.compile(r"[A-Za-z0-9-]*(?::[A-Za-z0-9-]*)?")


def _valid_url(url: str) -> bool:
    if re.search(r'[\s\x00-\x1f\x7f<>\\"]', url):
        return False
    try:
        parts = urlsplit(url)
        _ = parts.port
        return bool(
            parts.scheme in {"http", "https"}
            and parts.hostname
            and parts.username is None
        )
    except ValueError:
        return False


def _escape_entities(text: str) -> str:
    # CommonMark decodes character references in both labels and destinations.
    return re.sub(
        r"&(?=(?:[A-Za-z][A-Za-z0-9]{1,31}|#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6});)",
        "&amp;",
        text,
    )


def _escape_label(text: str) -> str:
    return re.sub(
        r"([\\\[\]*_`<>~|])", r"\\\1", _escape_entities(" ".join(text.splitlines()))
    )


def _render(cite: Citation, label: str, unavailable: str) -> str:
    if not _valid_url(cite.link):
        return unavailable
    label = label.strip()
    if not label or re.fullmatch(r"(?i)(?:https?://|//|www\.)\S+", label):
        label = cite.link
    target = _escape_entities(cite.link).replace("(", r"\(").replace(")", r"\)")
    return f"[{_escape_label(label)}]({target})"


class CitationLinks:
    """One request-local registry; pending text never spans message boundaries."""

    def __init__(
        self, lang: str | None = None, registry: CitationRegistry | None = None
    ):
        self._unavailable = "Link unavailable" if lang == "English" else "链接不可用"
        self.registry = registry or CitationRegistry()
        self._assistant = False
        self._after_bang = False
        self._pending = ""

    def process(self, frame: ChatBaseResponse) -> Iterator[ChatBaseResponse]:
        if isinstance(frame, ChatBOSResponse):
            self._after_bang = False
            self._assistant = frame.role == "assistant"
            self._pending = ""
        elif isinstance(frame, ChatEOSResponse):
            if tail := self._finish():
                yield ChatDeltaResponse.model_validate({"message": {"content": tail}})
            self._assistant = False
        elif isinstance(frame, ChatDeltaResponse):
            message = frame.message
            if message.tool_call_id:
                if frame.attrs and frame.attrs.citations:
                    self.registry.register(message.tool_call_id, frame.attrs.citations)
            elif self._assistant and message.content:
                text = self._feed(message.content)
                if text:
                    self._after_bang = text.endswith("!")
                if not text and not (
                    frame.attrs or message.reasoning_content or message.tool_calls
                ):
                    return
                frame = frame.model_copy(
                    update={
                        "message": message.model_copy(update={"content": text or None})
                    }
                )
        yield frame

    def _recover(self, fragment: str) -> str:
        # With no closing delimiter, discard only the token-shaped prefix.
        match = _FRAGMENT.match(fragment, len(WEB_REF_PREFIX))
        assert match is not None
        return self._unavailable + fragment[match.end() :]

    def _finish(self) -> str:
        tail, self._pending = self._pending, ""
        if tail.startswith(WEB_REF_PREFIX):
            return self._recover(tail.removesuffix("}"))
        return tail

    def _feed(self, text: str) -> str:
        data, self._pending = self._pending + text, ""
        out = []
        pos = 0
        markers = self.registry.ambiguous_markers
        while pos < len(data):
            if markers:
                match = _TOKEN_START.search(data, pos)
                start = match.start() if match else -1
            else:
                start = data.find("{", pos)
            if start < 0:
                break
            if start > pos:
                out.append(data[pos:start])
            candidate = data[start : start + WEB_REF_LIMIT]
            if candidate.startswith("["):
                # Match only known, canonical conflicting badges. Never use a
                # branch-wide first match as the destination of a restored ID.
                for marker, key in markers.items():
                    if data.startswith(marker, start):
                        number = marker[2 : marker.index("]")]
                        fallback = f"〔{number}〕"
                        cite = self.registry.resolve(key)
                        rendered = _render(cite, number, fallback) if cite else fallback
                        self._append_link(out, rendered)
                        pos = start + len(marker)
                        break
                    if len(data) - start < len(marker) and marker.startswith(
                        data[start:]
                    ):
                        self._pending = data[start:]
                        return "".join(out)
                else:
                    out.append("[")
                    pos = start + 1
                continue
            if not candidate.startswith(WEB_REF_PREFIX):
                if WEB_REF_PREFIX.startswith(candidate):
                    self._pending = candidate
                    return "".join(out)
                out.append("{")
                pos = start + 1
                continue

            # After the mode, the only legal next character is the closer.
            # Leave all following prose in the input, even across deltas.
            body = _BODY.match(candidate, len(WEB_REF_PREFIX))
            if body and body.end() < len(candidate) and candidate[body.end()] != "}":
                out.append(self._unavailable)
                pos = start + body.end()
                continue

            # Never consume a line break or the start of another token.
            boundary = _BOUNDARY.search(candidate, len(WEB_REF_PREFIX))
            if not boundary:
                if len(candidate) < WEB_REF_LIMIT:
                    self._pending = candidate
                    return "".join(out)
                out.append(self._recover(candidate))
                pos = start + WEB_REF_LIMIT
                continue
            pos = start + boundary.start()
            if data[pos] != "}":
                out.append(self._recover(data[start:pos]))
                continue
            # A delta may stop between the two closing braces.
            if pos + 1 == len(data) and len(candidate) < WEB_REF_LIMIT:
                self._pending = candidate
                return "".join(out)
            if not candidate.startswith(WEB_REF_SUFFIX, boundary.start()):
                out.append(self._unavailable)
                pos += 1
                continue
            pos += len(WEB_REF_SUFFIX)
            rendered = self._unavailable
            if body and body.end() == boundary.start():
                key, mode = body.groups()
                if cite := self.registry.resolve(key):
                    label = (cite.title or "") if mode == "T" else cite.link
                    rendered = _render(cite, label, self._unavailable)
            self._append_link(out, rendered)
        out.append(data[pos:])
        return "".join(out)

    def _append_link(self, out: list[str], rendered: str) -> None:
        # A Markdown link immediately following "!" becomes an image.
        after_bang = out[-1].endswith("!") if out else self._after_bang
        if after_bang and rendered.startswith("["):
            out.append(" ")
        out.append(rendered)
