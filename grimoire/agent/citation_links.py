"""Resolve reserved web references without interpreting surrounding Markdown."""

import re
from collections.abc import Iterator
from urllib.parse import urlsplit

from wizard_common.grimoire.entity.api import (
    ChatBaseResponse,
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import (
    WEB_REF_LIMIT,
    WEB_REF_PREFIX,
    Citation,
)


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


def _render(cite: Citation, field: str, unavailable: str) -> str:
    if not _valid_url(cite.link):
        return unavailable
    label = (cite.title or "").strip() if field == "title_ref" else cite.link
    if not label or re.fullmatch(r"(?i)(?:https?://|//|www\.)\S+", label):
        label = cite.link
    target = _escape_entities(cite.link).replace("(", r"\(").replace(")", r"\)")
    return f"[{_escape_label(label)}]({target})"


class CitationLinks:
    """One request-local registry; pending text never spans message boundaries."""

    def __init__(self, lang: str | None = None):
        self._unavailable = "Link unavailable" if lang == "English" else "链接不可用"
        self._web: dict[str, str] = {}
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
                        for field, token in cite.web_link_tokens().items():
                            self._web[token] = _render(cite, field, self._unavailable)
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

    def _finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._unavailable if tail.startswith(WEB_REF_PREFIX) else tail

    def _feed(self, text: str) -> str:
        data, self._pending = self._pending + text, ""
        out = []
        pos = 0
        while (start := data.find("【", pos)) >= 0:
            if start > pos:
                out.append(data[pos:start])
            candidate = data[start : start + WEB_REF_LIMIT]
            if not candidate.startswith(WEB_REF_PREFIX):
                if WEB_REF_PREFIX.startswith(candidate):
                    self._pending = candidate
                    return "".join(out)
                out.append("【")
                pos = start + 1
                continue

            # Never consume a line break or the start of another token.
            boundary = re.search(r"[】【\r\n]", candidate[1:])
            if not boundary:
                if len(candidate) < WEB_REF_LIMIT:
                    self._pending = candidate
                    return "".join(out)
                out.append(self._unavailable)
                pos = start + WEB_REF_LIMIT
                continue
            pos = start + 1 + boundary.start()
            if data[pos] != "】":
                out.append(self._unavailable)
                continue
            pos += 1
            rendered = self._web.get(data[start:pos], self._unavailable)
            # A Markdown link immediately following "!" becomes an image.
            after_bang = out[-1].endswith("!") if out else self._after_bang
            if after_bang and rendered.startswith("["):
                out.append(" ")
            out.append(rendered)
        out.append(data[pos:])
        return "".join(out)
