"""Expand link targets from this request's web tool results, not model URLs."""

import re
from collections.abc import Iterator
from urllib.parse import urlsplit

from wizard_common.grimoire.entity.api import (
    ChatBaseResponse,
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import Citation

_MARKER_URL = re.compile(r"https?://(C[0-9]+(?:-[A-Za-z0-9-]+)?)/?")
_RESERVED = re.compile(r"https?://C[0-9][^./:?#]*(?:[/?#].*)?")
_ID = re.compile(r"C[0-9]+(?:-[A-Za-z0-9-]+)?")
_PLACEHOLDERS = {"<url>", "<title>"}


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


def _escape_label(text: str) -> str:
    return re.sub(r"([\\\[\]*_`<>~|])", r"\\\1", " ".join(text.splitlines()))


def _render(label: str, citation: Citation | None, unavailable: str) -> str:
    if not citation or not _valid_url(citation.link):
        if label not in _PLACEHOLDERS:
            return label
        return (
            _escape_label((citation.title or "").strip() or unavailable)
            if citation
            else unavailable
        )
    url = citation.link
    if label == "<title>":
        label = _escape_label((citation.title or "").strip() or url)
    elif label == "<url>":
        label = _escape_label(url)
    # Escape Markdown delimiters without decoding or re-encoding query parameters.
    target = url.replace("(", r"\(").replace(")", r"\)")
    return f"[{label}]({target})"


class CitationLinks:
    """One instance per response stream. Only buffer a possible inline link."""

    def __init__(self, lang: str | None = None):
        self._unavailable = "Link unavailable" if lang == "English" else "链接不可用"
        self._web: dict[str, Citation] = {}
        self._depth = 0
        self._assistant = False
        self._pending = ""
        self._code = ""
        self._ticks = ""
        self._previous = ""
        self._escape_next = False

    def process(self, frame: ChatBaseResponse) -> Iterator[ChatBaseResponse]:
        if isinstance(frame, ChatBOSResponse):
            self._assistant = frame.role == "assistant"
            self._previous = self._code = self._ticks = ""
            self._escape_next = False
        elif isinstance(frame, ChatEOSResponse):
            if tail := self._finish():
                yield ChatDeltaResponse.model_validate({"message": {"content": tail}})
            self._assistant = False
        elif isinstance(frame, ChatDeltaResponse):
            message = frame.message
            if message.tool_call_id:
                if frame.attrs and frame.attrs.citations:
                    for cite in frame.attrs.citations:
                        if cite.source == "web" and _ID.fullmatch(cite.id):
                            self._web[cite.id] = cite
            elif self._assistant and message.content:
                text = self._feed(message.content)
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

    def _finish(self) -> str:
        pending, self._pending = self._pending, ""
        self._depth = 0
        label, end, target = pending[1:].partition("]")
        if label in _PLACEHOLDERS or (
            label.startswith("<") and any(p.startswith(label) for p in _PLACEHOLDERS)
        ):
            return ""
        if end and _RESERVED.fullmatch(target.removeprefix("(")):
            return label
        return pending

    def _complete_link(self) -> str:
        raw, self._pending = self._pending, ""
        label, _, target = raw[1:-1].partition("](")
        if match := _MARKER_URL.fullmatch(target):
            return _render(label, self._web.get(match[1]), self._unavailable)
        if label in _PLACEHOLDERS or _RESERVED.fullmatch(target):
            return _render(label, None, self._unavailable)
        # A sentence-end citation can support multiple unrelated links.
        return raw

    def _feed(self, text: str) -> str:
        out = []
        for char in text:
            escaped = self._escape_next
            self._escape_next = not escaped and char == "\\"
            previous, self._previous = self._previous, char
            if self._depth:
                if char in "\r\n" or len(self._pending) >= 4608:
                    out.append(self._finish())
                else:
                    self._pending += char
                    if not escaped:
                        if char == "(":
                            self._depth += 1
                        elif char == ")":
                            self._depth -= 1
                    if not self._depth:
                        out.append(self._complete_link())
                    continue
            if self._pending:
                if self._pending.endswith("]"):
                    if char == "(":
                        self._pending += char
                        self._depth = 1
                        continue
                    if self._pending[1:-1] in _PLACEHOLDERS:
                        self._pending = self._unavailable
                elif char not in "[\r\n" and len(self._pending) <= 513:
                    self._pending += char
                    continue
                out.append(self._pending)
                self._pending = ""

            # Count delimiters across deltas, including fences split by the model.
            if (
                (self._code or not escaped)
                and char in "`~"
                and (not self._ticks or self._ticks[0] == char)
            ):
                if len(self._ticks) < 128:
                    self._ticks += char
                out.append(char)
                continue
            if self._ticks:
                if not self._code and (self._ticks[0] == "`" or len(self._ticks) >= 3):
                    self._code = self._ticks
                elif self._ticks == self._code:
                    self._code = ""
                self._ticks = ""
            if not self._code and char == "[" and previous != "!" and not escaped:
                self._pending = char
            else:
                out.append(char)
        return "".join(out)
