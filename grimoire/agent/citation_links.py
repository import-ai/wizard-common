"""Expand link targets from this request's web tool results, not model URLs."""

import re
from collections.abc import Iterator
from html import unescape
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


def _has_address(text: str) -> bool:
    # A plain fallback can become a link again through Markdown autolinking.
    # Normalize only for detection; never use this string as a destination.
    visible = unescape(text.replace("\\", ""))
    return bool(
        re.search(
            r"(?i)(?:\b[a-z][a-z0-9+.-]{0,31}://|(?<!\w)//|\bwww\.|\bmailto:|\b[\w.+-]+@[\w.-]+\.\w+)",
            visible,
        )
    )


def _render(label: str, citation: Citation | None, unavailable: str) -> str:
    title = (citation.title or "").strip() if citation else ""
    if not citation or not _valid_url(citation.link):
        if label in _PLACEHOLDERS:
            return (
                unavailable
                if not title or _has_address(title)
                else _escape_label(title)
            )
        return unavailable if _has_address(label) else label

    url = citation.link
    if label == "<title>":
        label = _escape_label(title if title and not _has_address(title) else url)
    elif label == "<url>" or _has_address(label):
        label = _escape_label(url)
    # Escape Markdown delimiters without decoding or re-encoding query parameters.
    target = _escape_entities(url).replace("(", r"\(").replace(")", r"\)")
    return f"[{label}]({target})"


class CitationLinks:
    """One instance per response stream. Only buffer a possible inline link."""

    def __init__(self, lang: str | None = None):
        self._unavailable = "Link unavailable" if lang == "English" else "链接不可用"
        self._web: dict[str, Citation] = {}
        self._assistant = False
        self._reset_message()

    def _reset_message(self) -> None:
        self._depth = 0
        self._brackets: list[int] = []
        self._closed_label: int | None = None
        self._target_start = 0
        self._pending = ""
        self._code = ""
        self._ticks = ""
        self._indent = 0
        self._at_margin = False
        self._fenced = False
        self._closing = False
        self._previous = ""
        self._escape_next = False

    def process(self, frame: ChatBaseResponse) -> Iterator[ChatBaseResponse]:
        if isinstance(frame, ChatBOSResponse):
            self._assistant = frame.role == "assistant"
            self._reset_message()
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
        label = (
            pending[1 : self._target_start - 2]
            if self._target_start
            else pending[1:].removesuffix("]")
        )
        target = pending[self._target_start :]
        self._target_start = 0
        self._brackets.clear()
        self._closed_label = None
        if label in _PLACEHOLDERS or (
            label.startswith("<") and any(p.startswith(label) for p in _PLACEHOLDERS)
        ):
            return ""
        if _RESERVED.fullmatch(target):
            return _render(label, None, self._unavailable)
        return pending

    def _complete_link(self) -> str:
        raw, self._pending = self._pending, ""
        label = raw[1 : self._target_start - 2]
        target = raw[self._target_start : -1]
        self._target_start = 0
        if match := _MARKER_URL.fullmatch(target):
            return _render(label, self._web.get(match[1]), self._unavailable)
        if label in _PLACEHOLDERS or _RESERVED.fullmatch(target):
            return _render(label, None, self._unavailable)
        # A sentence-end citation can support multiple unrelated links.
        return raw

    def _in_code(self, char: str, escaped: bool, margin: bool) -> bool:
        """Keep inline spans separate from fences indented up to three spaces."""
        if self._ticks and char != self._ticks[0]:
            run, self._ticks = self._ticks, ""
            if self._fenced:
                self._closing = self._at_margin and run.startswith(self._code)
            elif self._code:
                if run == self._code:
                    self._code = ""
            elif self._at_margin and len(run) >= 3:
                self._code = run
                self._fenced = True
            elif run[0] == "`":
                self._code = run

        if self._closing:
            if char in "\r\n":
                self._code = ""
                self._fenced = False
                self._closing = False
            elif char not in " \t":
                self._closing = False

        if char in "`~" and (self._code or not escaped):
            if not self._ticks:
                self._at_margin = margin
            if len(self._ticks) < 128:
                self._ticks += char
            return True
        return bool(self._code)

    def _feed(self, text: str) -> str:
        out = []
        for char in text:
            escaped = self._escape_next
            self._escape_next = not escaped and char == "\\"
            previous, self._previous = self._previous, char
            margin = self._indent <= 3
            if char in "\r\n":
                self._indent = 0
            elif margin:
                self._indent = self._indent + 1 if char == " " else 4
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
                start, self._closed_label = self._closed_label, None
                if start is not None and char == "(":
                    # An inner link wins over a surrounding or unmatched '['.
                    out.append(self._pending[:start])
                    self._pending = self._pending[start:] + char
                    self._brackets.clear()
                    self._target_start = len(self._pending)
                    self._depth = 1
                    continue
                if not self._brackets:
                    if self._pending[1:-1] in _PLACEHOLDERS:
                        self._pending = self._unavailable
                elif char not in "\r\n" and len(self._pending) <= 513:
                    if not escaped:
                        if char == "[":
                            self._brackets.append(len(self._pending))
                        elif char == "]":
                            self._closed_label = self._brackets.pop()
                    self._pending += char
                    continue
                out.append(self._pending)
                self._pending = ""
                self._brackets.clear()

            if (
                not self._in_code(char, escaped, margin)
                and char == "["
                and previous != "!"
                and not escaped
            ):
                self._pending = char
                self._brackets.append(0)
            else:
                out.append(char)
        return "".join(out)
