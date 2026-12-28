"""Resolve reserved web references without interpreting surrounding Markdown."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from html import unescape
from urllib.parse import urlsplit

from wizard_common.grimoire.entity.api import (
    ChatBaseResponse,
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import Citation, format_cite_marker

_ID = re.compile(r"C[0-9]+(?:-[A-Za-z0-9-]+)?")
# Only the citation ID namespace is reserved, not general <ref> XML.
_HEAD = r'<ref\s+id\s*=\s*"'
_START = re.compile(_HEAD + r"C(?=[0-9]|\Z)")
# A delta can end between any two characters of the opening attribute.
_PARTIAL = re.compile(r'<ref\s+(?:i|id\s*(?:=\s*"?)?)?')
# This is a reserved wire token, not general XML. No arbitrary attributes or URLs.
_REF = re.compile(
    _HEAD + r'(?P<key>[^"<>]+)"'
    r'(?:\s+type\s*=\s*"(?P<kind>title|url)"|\s+text\s*=\s*"(?P<label>[^"<>\r\n]+)")?\s*/>'
)
_MAX_TOKEN = 512


@dataclass(frozen=True)
class Reference:
    key: str
    kind: str
    label: str = ""

    @classmethod
    def parse(cls, token: str) -> "Reference | None":
        match = _REF.fullmatch(token)
        if not match or not _ID.fullmatch(match["key"]):
            return None
        label = unescape(match["label"] or "").strip()
        kind = "text" if match["label"] else match["kind"] or "cite"
        return cls(match["key"], kind, label)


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


def _address(text: str) -> bool:
    # Never let an address supplied as a caption override a verified destination.
    return bool(re.search(r"(?i)(?:://|www\.|mailto:|//[^\s/]+\.|\S+@\S+\.\S+)", text))


def render_markdown(ref: Reference, cite: Citation | None, unavailable: str) -> str:
    if not cite or not _valid_url(cite.link):
        if ref.kind == "text" and ref.label and not _address(ref.label):
            return _escape_label(ref.label)
        return unavailable
    if ref.kind == "cite":
        return format_cite_marker(ref.key)
    label = (cite.title or "").strip() if ref.kind == "title" else ref.label
    # Only replace an entire address, not a title discussing a website.
    address_title = ref.kind == "title" and re.fullmatch(
        r"(?i)(?:https?://|//|www\.)\S+", label
    )
    if not label or address_title or (ref.kind == "text" and _address(label)):
        label = cite.link
    target = _escape_entities(cite.link).replace("(", r"\(").replace(")", r"\)")
    return f"[{_escape_label(label)}]({target})"


class CitationLinks:
    """One request-local registry; pending text never spans message boundaries."""

    def __init__(self, lang: str | None = None):
        self._unavailable = "Link unavailable" if lang == "English" else "链接不可用"
        self._web: dict[str, Citation] = {}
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
                    for cite in frame.attrs.citations:
                        if cite.source == "web" and _ID.fullmatch(cite.id):
                            self._web[cite.id] = cite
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

    def _invalid(self, token: str) -> str:
        # A broken token must not consume prose on following lines.
        head = _START.match(token)
        if not head:
            return token
        rest = token[head.end() :]
        newline = re.search(r"[\r\n]", rest)
        return self._unavailable + (rest[newline.start() :] if newline else "")

    def _finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._invalid(tail)

    def _feed(self, text: str) -> str:
        data = self._pending + text
        self._pending = ""
        out = []
        pos = 0
        while (start := data.find("<", pos)) >= 0:
            if start > pos:
                out.append(data[pos:start])
            limit = min(len(data), start + _MAX_TOKEN)
            head = _START.match(data, start, limit)
            if not head:
                if len(data) - start < _MAX_TOKEN and (
                    "<ref".startswith(data[start:]) or _PARTIAL.fullmatch(data, start)
                ):
                    self._pending = data[start:]
                    return "".join(out)
                out.append("<")
                pos = start + 1
                continue
            # Bound lookahead even when a model never terminates the token.
            end = head.end()
            while end < limit and data[end] not in "<>":
                end += 1
            if end == len(data) and end - start < _MAX_TOKEN:
                self._pending = data[start:]
                return "".join(out)
            if end == limit or data[end] != ">":
                out.append(self._invalid(data[start:end]))
                pos = end
                continue
            pos = end + 1
            ref = Reference.parse(data[start:pos])
            rendered = (
                render_markdown(ref, self._web.get(ref.key), self._unavailable)
                if ref
                else self._unavailable
            )
            # A Markdown link immediately following "!" becomes an image.
            after_bang = out[-1].endswith("!") if out else self._after_bang
            if after_bang and rendered.startswith("["):
                out.append(" ")
            out.append(rendered)
        out.append(data[pos:])
        return "".join(out)
