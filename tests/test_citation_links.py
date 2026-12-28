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
def test_marker_does_not_bind_an_ordinary_link(gap):
    text = f"[Home](https://docs.example.com/){gap}[[1]](C1-video)"
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]]) == text


def test_do_not_rewrite_visible_url_or_target():
    url = "https://example.org/guide"
    text = f"[{url}]({url}) [[1]](C1-video)"
    assert render(text) == text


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


def test_complete_direct_link_is_emitted_without_waiting_for_a_marker():
    links = CitationLinks()
    list(
        links.process(
            ChatDeltaResponse.model_validate(
                {"message": {"tool_call_id": "call"}, "attrs": {"citations": [WEB]}}
            )
        )
    )
    list(links.process(ChatBOSResponse(role="assistant")))
    frame = delta("[Docs](https://docs.example.com/)")
    assert list(links.process(frame)) == [frame]


def test_direct_link_followed_by_explicit_citation_link():
    text = "[site](https://other.example) [<title>](http://C1-video)"
    assert render(text) == f"[site](https://other.example) [Yoga]({URL})"


def test_multiple_sources_at_sentence_end_do_not_retarget_links():
    other = Citation(
        id="C10-yoga", source="web", link="https://example.org/other?p=10&v=1"
    )
    text = f"[A]({URL})、[B]({other.link})。 [[1]](C1-video) [[10]](C10-yoga)"
    assert render(text, [WEB, other]) == text
    assert render([text], [WEB, other]) == text


@pytest.mark.parametrize("slashes", [1, 2, 3, 4])
def test_escaped_backticks_across_deltas(slashes):
    prefix = "Use " + "\\" * slashes + "`"
    link = "[<title>](http://C1-video)"
    resolved = f"[Yoga]({URL})"
    if slashes % 2:
        text, expected = prefix + link, prefix + resolved
    else:
        text, expected = prefix + link + "` " + link, prefix + link + "` " + resolved
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]]) == expected
    assert render(text) == expected


def test_preserve_code_images_or_other_turns():
    raw = "[Play](https://example.org/WRONG) [[1]](C1-video)"
    assert render(raw, []) == raw
    assert render(raw, [WEB.model_copy(update={"source": "share"})]) == raw
    for text in (
        f"`{raw}`",
        "![image](https://example.org/img) [[1]](C1-video)",
        f"```md\n{raw}\n```",
    ):
        assert render(text) == text


@pytest.mark.parametrize(
    "label",
    [
        "观看 [HD] 版",
        r"观看 \[高清\] 版",
        "Watch [HD [1080p]]",
        r"Watch \] now",
        r"Watch \[ now",
    ],
)
def test_bracket_labels_across_deltas(label):
    text = f"[{label}](http://C1-video) [[1]](C1-video)"
    expected = f"[{label}]({URL}) [[1]](C1-video)"
    assert render(text) == expected
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]]) == expected
    assert render(f"[{label}](http://C99-bad)") == label


@pytest.mark.parametrize(
    "prefix",
    [
        "哈哈~~~ 推荐 ",
        "text ~~~\n",
        "   ~~~md\n[Sample](http://C1-video)\n   ~~~~  \n",
        "```python\nx = 1\n````\n",
        "~~~\nnot a close ~~~\n[Sample](http://C1-video)\n~~~\n",
        "~~~\n~~~ trailing text\n[Sample](http://C1-video)\n~~~\n",
    ],
)
def test_only_line_fences_hide_links(prefix):
    text = prefix + "[<title>](http://C1-video)"
    expected = prefix + f"[Yoga]({URL})"
    assert render(text) == expected
    assert render([text]) == expected


@pytest.mark.parametrize("entity", ["copy", "#169", "#xA9", "amp"])
def test_literal_entity_in_link_and_label(entity):
    url = f"https://example.org/?q=1&{entity};=yes&lang=en"
    cite = WEB.model_copy(update={"link": url, "title": "A &copy; B"})
    target = url.replace(f"&{entity};", f"&amp;{entity};")
    assert render("[<url>](http://C1-video)", [cite]) == f"[{target}]({target})"
    assert render("[<title>](http://C1-video)", [cite]) == f"[A &amp;copy; B]({target})"


@pytest.mark.parametrize("suffix", ["", "]"])
def test_outer_bracket_does_not_swallow_inner_link(suffix):
    text = "[See [<title>](http://C1-video)" + suffix
    assert render(text) == f"[See [Yoga]({URL})" + suffix


@pytest.mark.parametrize(
    "label",
    [
        "https://example.org/WRONG",
        " HTTP://example.org/wrong ",
        "www.example.org/wrong",
        "<https://example.org/wrong>",
        "**https://example.org/wrong**",
        "https&#58;//example.org/wrong",
        "Watch https://example.org/wrong",
        "//example.org/wrong",
    ],
)
def test_url_labels_never_supply_the_displayed_destination(label):
    text = f"[{label}](http://C1-video)"
    for i in range(len(text) + 1):
        assert render([text[:i], text[i:]]) == f"[{URL}]({URL})"
    assert render(f"[{label}](http://C99-unknown)") == "链接不可用"
    assert render(text, [WEB.model_copy(update={"link": ""})]) == "链接不可用"
    assert render(text[:-1]) == "链接不可用"


@pytest.mark.parametrize("label", ["<title>", "<url>"])
def test_url_title_cannot_restore_a_missing_link(label):
    cite = WEB.model_copy(update={"title": "https://example.org/WRONG"})
    text = f"[{label}](http://C1-video)"
    assert render(text, [cite]) == f"[{URL}]({URL})"
    assert (
        render(text, [cite.model_copy(update={"link": "javascript:bad"})])
        == "链接不可用"
    )


def test_plain_labels_and_unrelated_markdown_keep_their_meaning():
    assert render("[Watch HD](http://C1-video)") == f"[Watch HD]({URL})"
    assert render("[Watch HD](http://C99-unknown)") == "Watch HD"
    direct = "[https://example.org](https://example.org) [[1]](C1-video)"
    assert render(direct) == direct
    assert (
        render("`[https://wrong.example](http://C99-bad)`")
        == "`[https://wrong.example](http://C99-bad)`"
    )
