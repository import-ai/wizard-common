import random

import pytest

from wizard_common.grimoire.agent.citation_links import CitationLinks
from wizard_common.grimoire.entity.api import (
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
)
from wizard_common.grimoire.entity.retrieval import (
    WEB_REF_LIMIT,
    WEB_REF_PREFIX,
    Citation,
)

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
        id="C4-watch",
        source="web",
        title="Watch",
        link="https://example.org/7621188255283671910",
    )
    refs = [WEB, ten, four]
    title = "{{ref:C1-video:T}}"
    address = "{{ref:C10-yoga:U}}"
    assert title in WEB.to_prompt() and address in ten.to_prompt()
    assert URL not in WEB.to_prompt()
    text = f"See {title} [[1]](C1-video) {address} [[10]](C10-yoga) {{{{ref:C4-watch:T}}}} [[4]](C4-watch)"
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
    assert render(prefix + "{{ref:C1-video:T}}") == prefix + f"[Yoga]({URL})"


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
        render("{{ref:C1-video:U}}", [WEB.model_copy(update={"link": target})])
        == "链接不可用"
    )


def test_no_history_or_private_target():
    text = "{{ref:C1-video:T}}"
    assert render(text) == f"[Yoga]({URL})"
    private = WEB.model_copy(update={"source": "share"})
    assert "title_ref" not in private.to_prompt()
    assert "title_ref" not in WEB.to_prompt(exclude_id=True)
    for sources in ([], [private], [WEB.model_copy(update={"id": "C1-other"})]):
        assert render(text, sources) == "链接不可用"


@pytest.mark.parametrize(
    "bad",
    [
        "{{ref:C99-bad:T}}",
        "{{ref:C1-video:X}}",
        "{{ref:C1-video:Watch}}",
        "{{ref:C1-video:https://example.org/WRONG}}",
        "{{ref:C1-video: T}}",
        "{{ref:C1-",
        "{{ref:}}",
    ],
)
def test_only_exact_registered_tokens_resolve(bad):
    assert render(bad) == render([bad]) == "链接不可用"


def test_escaping():
    cite = WEB.model_copy(
        update={
            "link": "https://example.org/a(b)?q=1&copy;=yes&lang=en",
            "title": "A [test]\n*B*",
        }
    )
    assert (
        render("{{ref:C1-video:T}}", [cite])
        == r"[A \[test\] \*B\*](https://example.org/a\(b\)?q=1&amp;copy;=yes&lang=en)"
    )


def test_non_content_and_partial_deltas():
    links = CitationLinks("English")
    for role in ("user", "system", "tool"):
        list(links.process(ChatBOSResponse(role=role)))
        frame = delta("{{ref:C1-video:T}}")
        assert list(links.process(frame)) == [frame]
    list(links.process(ChatBOSResponse(role="assistant")))
    assert list(links.process(delta("Hello {{re"))) == [delta("Hello ")]
    frame = delta("f:C", reasoning_content="think")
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
        '<ref id="C1-video" text="Custom"/>',
        "【瑜伽】 【reference】 【ref",
        "【ref:C1-video:T】",
        '{{name}} {{ ref }} {{reference}} {{ref}} {{"id": 1}}',
        '{"nested": {"key": "{{value}}"}}',
        "{{re",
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


def test_exclamation_before_reference_does_not_create_markdown_image():
    text = "Try it!{{ref:C1-video:T}}"
    expected = f"Try it! [Yoga]({URL})"
    for split in range(len(text) + 1):
        assert render([text[:split], text[split:]]) == expected
    assert render(text) == expected
    image = "Try it![image](https://example.org)"
    assert render(image) == image


@pytest.mark.parametrize(
    "title",
    ["如何访问 www.example.org？", "Guide to https://example.org", "mailto: 使用说明"],
)
def test_tool_titles_are_not_model_supplied_addresses(title):
    cite = WEB.model_copy(update={"title": title})
    token = "{{ref:C1-video:T}}"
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
    assert render("{{ref:C1-video:T}}", [cite]) == f"[{URL}]({URL})"


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_cutoff_never_consumes_the_next_line(newline):
    token = "{{ref:C1-video:T}}"
    prose = newline + "建议练习时长 > 10 分钟。" + newline + "> 不要勉强。"
    for end in range(len(WEB_REF_PREFIX), len(token)):
        broken = token[:end]
        assert render(broken) == "链接不可用"
        assert render(broken + prose + token) == f"链接不可用{prose}[Yoga]({URL})"


def test_oversized_and_interrupted_tokens_are_bounded():
    links = CitationLinks()
    assert (
        links._feed(WEB_REF_PREFIX + "x" * (WEB_REF_LIMIT - len(WEB_REF_PREFIX)))
        == "链接不可用"
    )
    assert not links._pending
    assert render("{{ref:C1-{{ref:C1-video:T}}") == f"链接不可用[Yoga]({URL})"
    long_id = WEB.model_copy(update={"id": "C1-" + "a" * WEB_REF_LIMIT})
    assert "title_ref" not in long_id.to_prompt()


def test_random_stream_partitions():
    rng = random.Random(3503)
    samples = [
        ("{{ref:C1-video:T}}", f"[Yoga]({URL})"),
        ("{{ref:C1-video:U}}", f"[{URL}]({URL})"),
        ("{{ref:C1-missing:T}}", "链接不可用"),
        ("{{ref:C1-\n> next", "链接不可用\n> next"),
        ("{{ref:C1-video:Custom}}", "链接不可用"),
    ]
    for plain in [
        "【推荐】",
        "普通文字",
        "[Home](https://example.com/)",
        "[[1]](C1-video)",
        "{{re",
        " <ref /> ",
    ]:
        samples.append((plain, plain))
    for _ in range(100):
        sequence = rng.choices(samples, k=12)
        text = "".join(s for s, _ in sequence)
        expected = "".join(s for _, s in sequence)
        cuts = sorted([0, len(text), *rng.choices(range(len(text)), k=25)])
        assert render([text[i:j] for i, j in zip(cuts, cuts[1:])]) == expected


@pytest.mark.parametrize("kind", ["T", "U"])
@pytest.mark.parametrize(
    "suffix",
    [
        "，建议每天练习 10 分钟。 [[1]](C1-video)",
        " [[1]](C1-video) ",
        "Next sentence.",
        "正文有一个右括号}不能当作引用结束符。",
        "[Home](https://example.org/guide)",
    ],
)
def test_missing_closer_preserves_inline_content(kind, suffix):
    broken = f"{{{{ref:C1-video:{kind}"
    token = "{{ref:C1-video:T}}"
    for tail, rendered in [("", ""), (token, f"[Yoga]({URL})")]:
        text = broken + suffix + tail
        expected = "链接不可用" + suffix + rendered
        for split in range(len(text) + 1):
            assert render([text[:split], text[split:]]) == expected
        assert render(text) == expected


def test_broken_token_releases_prose_without_waiting_for_eos():
    links = CitationLinks()
    assert links._feed("{{ref:C1-video:T") == ""
    assert links._feed("，建议练习。") == "链接不可用，建议练习。"
    assert not links._pending


def test_incomplete_id_preserves_trailing_prose():
    token = "{{ref:C1-video:T}}"
    for end in range(len(WEB_REF_PREFIX), len(token)):
        for suffix in ["，正文。", " [[1]](C1-video)", "[Home](https://example.org)"]:
            text = token[:end] + suffix
            assert render(text) == render([text]) == "链接不可用" + suffix


@pytest.mark.parametrize("mode", ["T", "U"])
def test_ascii_braces_are_stream_safe(mode):
    token = "{{ref:C1-video:" + mode + "}}"
    label = WEB.title if mode == "T" else URL
    original = '{{name}} {"a":1} '
    text = original + token + token + " {{other}}"
    expected = original + f"[{label}]({URL})" * 2 + " {{other}}"
    assert render(text) == expected
    for split in range(len(text) + 1):
        assert render([text[:split], text[split:]]) == expected
    for suffix in ["", "，正文。", " [[1]](C1-video)", "Next", "\n下一行"]:
        incomplete = token[:-1] + suffix
        assert render(incomplete) == render([incomplete]) == "链接不可用" + suffix
    assert render(token[:-1] + token) == "链接不可用" + f"[{label}]({URL})"


def test_same_token_with_two_destinations_never_chooses_one():
    other = WEB.model_copy(update={"link": "https://example.org/other"})
    for token in WEB.web_link_tokens().values():
        assert render([token], [WEB, other, WEB]) == "链接不可用"


@pytest.mark.parametrize("mode", ["active", "resume", "conflict", "same", "fresh"])
def test_only_active_collisions_rewrite_badges(mode):
    from wizard_common.grimoire.agent.citation_registry import CitationRegistry
    from wizard_common.grimoire.entity.api import MessageDto

    old = WEB.model_copy(update={"link": "https://example.org/old"})
    current = WEB if mode != "same" else old
    history = [
        MessageDto.model_validate(
            {
                "message": {"role": "tool", "tool_call_id": call},
                "attrs": {"citations": [cite]},
            }
        )
        for call, cite in [("old", old), ("current", current)]
    ]
    registry = CitationRegistry(history)
    if mode == "conflict":
        registry.register("old", [old])
    if mode != "fresh":
        registry.register("current", [current])
    if mode == "resume":
        saved = registry.snapshot()
        registry = CitationRegistry(history)
        registry.restore(saved, history, resume=True)

    marker = "[[1]](C1-video)"
    text = "{{ref:C1-video:T}} " + marker + " [[2]](C2-other) end"
    if mode == "fresh":
        assert not registry.ambiguous_markers
        expected = f"链接不可用 {marker}"
    elif mode == "conflict":
        expected = "链接不可用 〔1〕"
    elif mode == "same":
        expected = f"[Yoga]({old.link}) {marker}"
    else:
        expected = f"[Yoga]({URL}) [1]({URL})"
    for i in range(len(text) + 1):
        links = CitationLinks(registry=registry)
        output = "".join(
            item.message.content or ""
            for frame in [
                ChatBOSResponse(role="assistant"),
                delta(text[:i]),
                delta(text[i:]),
                ChatEOSResponse(),
            ]
            for item in links.process(frame)
            if isinstance(item, ChatDeltaResponse)
        )
        assert output == expected + " [[2]](C2-other) end"


@pytest.mark.parametrize("source", ["private", "share", None])
@pytest.mark.parametrize("scope", ["web", "resource", "both", "reverse"])
def test_mixed_source_collision_never_links_to_another_target(source, scope):
    from wizard_common.grimoire.agent.citation_registry import CitationRegistry
    from wizard_common.grimoire.entity.api import MessageDto

    resource = WEB.model_copy(update={"source": source, "link": "privateResource1"})
    pairs = [("resource", resource), ("web", WEB)]
    if scope in ("resource", "reverse"):
        pairs.reverse()
    history = [
        MessageDto.model_validate(
            {
                "message": {"role": "tool", "tool_call_id": call},
                "attrs": {"citations": [cite]},
            }
        )
        for call, cite in pairs
    ]
    registry = CitationRegistry(history)
    for call, cite in pairs:
        if scope in ("both", "reverse", call):
            registry.register(call, [cite])

    text = "{{ref:C1-video:T}} [[1]](C1-video)"
    expected = f"[Yoga]({URL}) [1]({URL})" if scope == "web" else "链接不可用 〔1〕"
    saved = registry.snapshot()
    restored = CitationRegistry(history)
    restored.restore(saved, history, resume=True)
    for state in (registry, restored):
        links = CitationLinks(registry=state)
        frames = [
            ChatBOSResponse(role="assistant"),
            *map(delta, text),
            ChatEOSResponse(),
        ]
        assert (
            "".join(
                item.message.content or ""
                for frame in frames
                for item in links.process(frame)
                if isinstance(item, ChatDeltaResponse)
            )
            == expected
        )
