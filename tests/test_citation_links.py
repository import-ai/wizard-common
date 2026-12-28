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


def test_copy_tool_tokens_across_all_chunk_boundaries():
    ten = Citation(id="C10-yoga", source="web", link="https://example.org/BV19o67BBE33")
    four = Citation(
        id="C4-watch", source="web", link="https://example.org/7621188255283671910"
    )
    refs = [WEB, ten, four]
    title = '<ref id="C1-video" type="title"/>'
    address = '<ref id="C10-yoga" type="url"/>'
    assert title in WEB.to_prompt() and address in ten.to_prompt()
    assert URL not in WEB.to_prompt()
    text = f'See {title} [[1]](C1-video) {address} <ref id="C10-yoga"/> <ref id="C4-watch" text="Watch"/> [[4]](C4-watch)'
    expected = f"See [Yoga]({URL}) [[1]](C1-video) [{ten.link}]({ten.link}) [[10]](C10-yoga) [Watch]({four.link}) [[4]](C4-watch)"
    for split in range(len(text) + 1):
        assert render([text[:split], text[split:]], refs) == expected
    assert render(text, refs) == expected


@pytest.mark.parametrize(
    "prefix",
    [
        "哈哈~~~ 推荐 ",
        r"Use \` now ",
        "[unclosed ",
        "```py\nprint(1)\n````\n",
        "≤ 3 < 4, <reference> ",
        "[site](https://other.example) ",
    ],
)
def test_surrounding_markdown_is_not_parsed(prefix):
    text = prefix + '<ref id="C1-video" text="Watch [HD] &quot;now&quot;"/>'
    assert render(text) == prefix + rf'[Watch \[HD\] "now"]({URL})'


@pytest.mark.parametrize(
    "label", ["Python // 运算符教程", "初级 // 进阶", "Watch", "中文", "A / B"]
)
def test_human_labels_are_not_addresses(label):
    assert render(f'<ref id="C1-video" text="{label}"/>') == f"[{label}]({URL})"
    assert (
        render(
            '<ref id="C1-video" type="title"/>',
            [WEB.model_copy(update={"title": label})],
        )
        == f"[{label}]({URL})"
    )
    assert render(f'<ref id="C99-missing" text="{label}"/>') == label


@pytest.mark.parametrize(
    "label",
    [
        "https://example.org/WRONG",
        "www.example.org",
        "//example.org/a",
        "https&#58;//example.org/wrong",
    ],
)
def test_address_labels_use_verified_targets_only(label):
    assert render(f'<ref id="C1-video" text="{label}"/>') == f"[{URL}]({URL})"
    assert render(f'<ref id="C99-bad" text="{label}"/>') == "链接不可用"


@pytest.mark.parametrize(
    "target",
    [
        "",
        "javascript:alert(1)",
        "http://",
        "https://[",
        "https://a b",
        "https://u:p@host",
        "https://host:99999",
    ],
)
def test_invalid_targets_do_not_link(target):
    assert (
        render(
            '<ref id="C1-video" type="url"/>', [WEB.model_copy(update={"link": target})]
        )
        == "链接不可用"
    )


def test_no_history_or_private_target():
    text = '<ref id="C1-video" type="title"/>'
    assert render(text) == f"[Yoga]({URL})"
    private = WEB.model_copy(update={"source": "share"})
    assert "title_ref" not in private.to_prompt()
    assert "title_ref" not in WEB.to_prompt(exclude_id=True)
    for sources in ([], [private], [WEB.model_copy(update={"id": "C1-other"})]):
        assert render(text, sources) == "链接不可用"


@pytest.mark.parametrize(
    "bad",
    [
        '<ref id="C99-bad"/>',
        '<ref id="C1-video" type="wrong"/>',
        '<ref id="C1-video" href="https://wrong"/>',
        '<ref id="C1-',
        '<ref id="C1-xxx">',
    ],
)
def test_bad_markers_and_interrupted_streams(bad):
    assert render(bad) == "链接不可用"
    assert render([bad]) == "链接不可用"


def test_recover_after_oversized_or_unterminated_marker():
    valid = '<ref id="C1-video" type="title"/>'
    for broken in ('<ref id="oops" ', "<ref " + "x" * 1000):
        assert render(broken + valid).endswith(f"[Yoga]({URL})")
        assert render([broken + valid]) == render(broken + valid)


def test_escaping():
    cite = WEB.model_copy(
        update={
            "link": "https://example.org/a(b)?q=1&copy;=yes&lang=en",
            "title": "A [test]\n*B*",
        }
    )
    assert (
        render('<ref id="C1-video" type="title"/>', [cite])
        == r"[A \[test\] \*B\*](https://example.org/a\(b\)?q=1&amp;copy;=yes&lang=en)"
    )


def test_non_content_and_partial_deltas():
    links = CitationLinks("English")
    for role in ("user", "system", "tool"):
        list(links.process(ChatBOSResponse(role=role)))
        frame = delta('<ref id="C1-video"/>')
        assert list(links.process(frame)) == [frame]
    list(links.process(ChatBOSResponse(role="assistant")))
    assert list(links.process(delta("Hello <re"))) == [delta("Hello ")]
    frame = delta('f id="C', reasoning_content="think")
    assert list(links.process(frame))[0].message.reasoning_content == "think"
    assert list(links.process(ChatEOSResponse())) == [
        delta("Link unavailable"),
        ChatEOSResponse(),
    ]


@pytest.mark.parametrize("citations", [(), (WEB,)])
@pytest.mark.parametrize(
    "text",
    [
        '示例：`<ref name="source">文献</ref>`',
        '<ref id="xxx">',
        '<ref id="chapter">ordinary XML</ref>',
        '<ref id="Chapter">ordinary XML</ref>',
        "<ref 是什么？请看下面这段说明。",
        "literal <ref ",
    ],
)
def test_non_protocol_text_is_preserved(text, citations):
    for split in range(len(text) + 1):
        assert render([text[:split], text[split:]], citations) == text
    assert render(text, citations) == text


@pytest.mark.parametrize("bang", ["!", '<ref id="C99" text="!"/>'])
def test_exclamation_before_reference_does_not_create_markdown_image(bang):
    text = f'Try it{bang}<ref id="C1-video" type="title"/>'
    expected = f"Try it! [Yoga]({URL})"
    for split in range(len(text) + 1):
        assert render([text[:split], text[split:]]) == expected
    assert render(text) == expected
    assert render('Try it!<ref id="C9" text="Watch"/>') == "Try it!Watch"
    assert (
        render("Try it![image](https://example.org)")
        == "Try it![image](https://example.org)"
    )


@pytest.mark.parametrize(
    "title",
    ["如何访问 www.example.org？", "Guide to https://example.org", "mailto: 使用说明"],
)
def test_tool_titles_are_not_model_supplied_addresses(title):
    cite = WEB.model_copy(update={"title": title})
    token = '<ref id="C1-video" type="title"/>'
    assert token in cite.to_prompt()
    assert render(token, [cite]) == f"[{title}]({URL})"
    assert render(token, []) == "链接不可用"


@pytest.mark.parametrize(
    "title",
    [
        "https://example.org/WRONG",
        "  HTTP://example.org/WRONG  ",
        "//example.org/a",
        "www.example.org/a",
    ],
)
def test_address_only_title_displays_verified_link(title):
    cite = WEB.model_copy(update={"title": title})
    assert render('<ref id="C1-video" type="title"/>', [cite]) == f"[{URL}]({URL})"


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ('<ref  id="C1-video" type="title"/>', f"[Yoga]({URL})"),
        ('<ref\tid = "C1-video"  type = "url" />', f"[{URL}]({URL})"),
        ('<ref\n id="C1-video"\n text = "Watch  now"\n/>', f"[Watch  now]({URL})"),
        ('<ref  id="C1-video" />', "[[1]](C1-video)"),
        ('<ref  id = "C99-missing" type="title"/>', "链接不可用"),
        ('<ref   id = "C1-', "链接不可用"),
        ('<ref  name="source">note</ref>', '<ref  name="source">note</ref>'),
        ('<ref  id = "Chapter"/>', '<ref  id = "Chapter"/>'),
    ],
)
def test_reference_spacing_at_every_boundary(token, expected):
    for split in range(len(token) + 1):
        assert render([token[:split], token[split:]]) == expected
    assert render(token) == expected


def test_incomplete_multiline_reference_does_not_swallow_next_paragraph():
    text = '<ref  id="C1-\n下一段正文。\n<ref id="C1-video" type="title"/>'
    expected = f"链接不可用\n下一段正文。\n[Yoga]({URL})"
    assert render(text) == render([text]) == expected
    assert render(['<ref id="C1-\n正文']) == "链接不可用\n正文"


def test_unknown_multiline_reference_hides_the_whole_token():
    assert render('<ref\n id="C99-missing"\n type="title" />') == "链接不可用"
