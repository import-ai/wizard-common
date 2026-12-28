import pytest

from wizard_common.grimoire.agent.citation_links import CitationLinks
from wizard_common.grimoire.entity.api import (
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import Citation

URL = "https://example.org/watch/BV11auGzHEyC?p=2&t=90%2B1#video"
WEB = Citation(id="C1-video", source="web", title="Yoga", link=URL)


def delta(text, **message):
    return ChatDeltaResponse.model_validate({"message": {"content": text, **message}})


def render(parts, citations=(WEB,)):
    links = CitationLinks()
    frames = [
        ChatBOSResponse(role="tool"),
        ChatDeltaResponse.model_validate(
            {
                "message": {"tool_call_id": "search"},
                "attrs": {"citations": citations},
            }
        ),
        ChatEOSResponse(),
        ChatBOSResponse(role="assistant"),
        *map(delta, parts),
        ChatEOSResponse(),
    ]
    return "".join(
        item.message.content or ""
        for frame in frames
        for item in links.process(frame)
        if isinstance(item, ChatDeltaResponse)
    )


def test_every_split_and_single_character_deltas():
    sources = [
        WEB,
        Citation(id="C10-video", source="web", link="https://example.org/BV19o67BBE33"),
        Citation(
            id="C4-video", source="web", link="https://example.org/7621188255283671910"
        ),
    ]
    text = "See [<title>](http://C1-video) [[1]](C1-video) [<url>](http://C10-video) [[10]](C10-video) [Watch](http://C4-video) [[4]](C4-video)"
    expected = f"See [Yoga]({URL}) [[1]](C1-video) [{sources[1].link}]({sources[1].link}) [[10]](C10-video) [Watch]({sources[2].link}) [[4]](C4-video)"
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]], sources) == expected
    assert render(text, sources) == expected


@pytest.mark.parametrize(
    "text",
    [
        "[[1]] [[1]](C1-video) [website](http://C1.example.com) [1]",
        "`[<url>](http://C1-video)`",
        "```md\n[<title>](http://C1-video)\n```",
        "~~~md\n[Watch](http://C1-video)\n~~~",
        "![image](http://C1-video) [site](https://example.com)",
    ],
)
def test_preserve_other_markdown(text):
    assert render(text) == text


@pytest.mark.parametrize(
    "link",
    [
        "",
        "javascript:alert(1)",
        "https://",
        "https://[",
        "http://user:pass@host",
        "https://host/foo\nbar",
        "https://host:99999",
    ],
)
def test_bad_destination(link):
    assert (
        render("[Watch](http://C1-video)", [WEB.model_copy(update={"link": link})])
        == "Watch"
    )


def test_no_cross_request_or_private_links():
    assert render("[Watch](http://C1-video)") == f"[Watch]({URL})"
    for citations in ([], [WEB.model_copy(update={"source": "share"})]):
        assert render("[Watch](http://C1-video)", citations) == "Watch"
    assert render("[Watch](http://C1-other)") == "Watch"
    assert render("[<url>](http://C99-missing)") == "链接不可用"
    assert render("Start [<title>](http://C1-") == "Start "
    assert render("Start [Watch](http://C1-") == "Start Watch"


def test_escape_title_and_target():
    citation = WEB.model_copy(
        update={"title": "A [test](url)\n*B*", "link": "https://example.org/a(b)"}
    )
    assert (
        render("[<title>](http://C1-video)", [citation])
        == r"[A \[test\](url) \*B\*](https://example.org/a\(b\))"
    )


def test_non_content_and_partial_deltas():
    links = CitationLinks()
    for role in ("user", "system", "tool"):
        list(links.process(ChatBOSResponse(role=role)))
        frame = delta("[Watch](http://C1-video)")
        assert list(links.process(frame)) == [frame]
    list(links.process(ChatBOSResponse(role="assistant")))
    assert list(links.process(delta("Hello ["))) == [delta("Hello ")]
    assert not list(links.process(delta("<title>")))
    assert (
        list(links.process(delta("](http://C", reasoning_content="think")))[
            0
        ].message.reasoning_content
        == "think"
    )
    assert list(links.process(ChatEOSResponse())) == [ChatEOSResponse()]
