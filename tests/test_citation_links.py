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


@pytest.mark.parametrize(
    "text,expected",
    [
        ("[<url>](http://C1-video/)", f"[{URL}]({URL})"),
        ("[<title>](https://C1-video)", f"[Yoga]({URL})"),
        ("[<title>](http://C99_unknown)", "链接不可用"),
        ("[<url>](http://C1-video?foo=bar)", "链接不可用"),
        ("[<title>](not-a-citation)", "链接不可用"),
        ("[<url>](https://wrong.example/)", "链接不可用"),
        ("[Watch](https://C99_unknown)", "Watch"),
        ("[Watch `HD`](http://C1-video)", f"[Watch `HD`]({URL})"),
        ("[<url>] here", "链接不可用 here"),
    ],
)
def test_noncanonical_marker_targets(text, expected):
    assert render(text) == expected
    assert render([text]) == expected


@pytest.mark.parametrize("gap", ["", " ", "。 ", ". "])
def test_adjacent_marker_overrides_fabricated_link(gap):
    text = f"[Watch](https://example.org/watch/WRONG){gap}[[1]](C1-video)"
    expected = f"[Watch]({URL}){gap}[[1]](C1-video)"
    assert render(text) == expected
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]]) == expected


def test_correct_visible_url_as_well_as_destination():
    wrong = "https://example.org/WRONG"
    assert (
        render(f"[{wrong}]({wrong}) [[1]](C1-video)")
        == f"[{URL}]({URL}) [[1]](C1-video)"
    )


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        " unrelated [[1]](C1-video)",
        " [[10]](C1-video)",
        " [[1]](C1-other)",
        " [[1]]",
        " [[1]](C1-",
        "\n[[1]](C1-video)",
        " `[[1]](C1-video)`",
        " [[1]](C1-video-extra)",
        " [normal](https://other.example)",
    ],
)
def test_leave_unassociated_links_alone(suffix):
    text = "[Docs](https://example.org/help(v2)?id=1&v=2)" + suffix
    assert render(text) == text


def test_adjacent_link_and_marker_are_not_exposed_early():
    links = CitationLinks()
    list(
        links.process(
            ChatDeltaResponse.model_validate(
                {"message": {"tool_call_id": "call"}, "attrs": {"citations": [WEB]}}
            )
        )
    )
    list(links.process(ChatBOSResponse(role="assistant")))
    assert not list(
        links.process(delta("[Watch](https://example.org/WRONG) [[1]](C1-"))
    )
    assert (
        list(links.process(delta("video)")))[0].message.content
        == f"[Watch]({URL}) [[1]](C1-video)"
    )


def test_replay_next_link_after_failed_marker_lookahead():
    text = "[site](https://other.example) [<title>](http://C1-video)"
    assert render(text) == f"[site](https://other.example) [Yoga]({URL})"


def test_repair_three_distinct_direct_links_and_preserve_parameters():
    sources = [
        WEB,
        Citation(
            id="C10-yoga",
            source="web",
            link="https://example.org/BV19o67BBE33?p=10&v=1",
        ),
        Citation(
            id="C4-video", source="web", link="https://example.org/7621188255283671910"
        ),
    ]
    wrong, expected = [], []
    for index, cite in zip((1, 10, 4), sources, strict=True):
        marker = f"[[{index}]]({cite.id})"
        wrong.append(f"[Play](https://example.org/WRONG) {marker}")
        expected.append(f"[Play]({cite.link}) {marker}")
    assert render("\n".join(wrong), sources) == "\n".join(expected)


def test_failed_lookahead_does_not_rewrite_code_images_or_other_turns():
    raw = "[Play](https://example.org/WRONG) [[1]](C1-video)"
    assert render(raw, []) == raw
    assert render(raw, [WEB.model_copy(update={"source": "share"})]) == raw
    for text in (
        f"`{raw}`",
        "![image](https://example.org/img) [[1]](C1-video)",
        f"```md\n{raw}\n```",
    ):
        assert render(text) == text
