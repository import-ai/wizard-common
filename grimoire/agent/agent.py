import asyncio
import json as jsonlib
import os
import time
from abc import ABC
from collections.abc import Collection
from contextlib import aclosing
from functools import partial
from importlib.resources import files
from typing import AsyncIterable, Iterable

from common.template_parser import TemplateParser
from common.trace_info import TraceInfo
from common.utils import remove_continuous_break_lines
from openai import AsyncStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from opentelemetry import propagate, trace

from wizard_common.grimoire.agent.citation_links import CitationLinks
from wizard_common.grimoire.agent.citation_registry import CitationRegistry
from wizard_common.grimoire.agent.loop_guard import (
    GuardAction,
    GuardDecision,
    GuardReason,
    LoopGuard,
    compose_loop_guard_telemetry,
    render_guard_model_note,
    render_guard_user_text,
    render_guard_warn_note,
    render_loop_stop_instruction,
)
from wizard_common.grimoire.agent.request_trace import record_agent_request
from wizard_common.grimoire.agent.saved_resource import saved_resource_prompt_content
from wizard_common.grimoire.agent.tool_executor import ToolExecutor
from wizard_common.grimoire.agent.tps_calculator import TPSCalculator
from wizard_common.grimoire.base_streamable import BaseStreamable, ChatResponse
from wizard_common.grimoire.config import GrimoireAgentConfig
from wizard_common.grimoire.entity.api import (
    AgentRequest,
    ChatBaseResponse,
    ChatBOSResponse,
    ChatDeltaResponse,
    ChatEOSResponse,
    ChatMetricsResponse,
    ChatQueryAttrsResponse,
    ChatRequestOptions,
    MessageAttrs,
    MessageDto,
)
from wizard_common.grimoire.entity.chunk import ResourceChunkRetrieval
from wizard_common.grimoire.entity.tools import (
    ALL_TOOLS,
    PrivateSearchResourceType,
    PrivateSearchTool,
    Resource,
    ToolDict,
    ToolExecutorConfig,
)
from wizard_common.grimoire.retriever.base import BaseRetriever
from wizard_common.grimoire.retriever.relevance import RelevanceChecker
from wizard_common.grimoire.retriever.reranker import (
    Reranker,
    get_merged_description,
    get_tool_executor_config,
)
from wizard_common.grimoire.retriever.resource_search import ResourceSearch
from wizard_common.grimoire.retriever.visible_client import (
    BackendVisibleBaseClient,
    BackendVisibleClient,
)
from wizard_common.grimoire.retriever.web_search import WebSearch
from wizard_common.grimoire.thinking import get_thinking_models

DEFAULT_TOOL_NAME: str = "private_search"
json_dumps = partial(jsonlib.dumps, ensure_ascii=False, separators=(",", ":"))
tracer = trace.get_tracer(__name__)


class UserQueryPreprocessor:
    PRIVATE_SEARCH_TOOL_NAME: str = "private_search"

    @classmethod
    @tracer.start_as_current_span("UserQueryPreprocessor.with_related_resources_")
    async def with_related_resources_(
        cls, message: MessageDto, tool_executor_config: dict[str, ToolExecutorConfig]
    ) -> MessageDto:
        tools = ToolDict(message.attrs.tools or [])
        span = trace.get_current_span()
        span.set_attribute(
            "tool_names", json_dumps([tool.name for tool in message.attrs.tools or []])
        )
        if tool := tools.get(cls.PRIVATE_SEARCH_TOOL_NAME):
            span.set_attributes(
                {
                    "private_search.selected_resources": json_dumps(
                        [
                            r.model_dump(exclude_none=True, mode="json")
                            for r in tool.resources or []
                        ]
                    ),
                }
            )
            if (
                not tool.resources
                or all(
                    r.type == PrivateSearchResourceType.FOLDER for r in tool.resources
                )
            ) and cls.PRIVATE_SEARCH_TOOL_NAME in tool_executor_config:
                func = tool_executor_config[cls.PRIVATE_SEARCH_TOOL_NAME]["func"]
                retrievals: list[ResourceChunkRetrieval] = await func(
                    message.message["content"]
                )
                related_resources: list[Resource] = []
                for r in retrievals:
                    if r.chunk.resource_id not in [res.id for res in related_resources]:
                        related_resources.append(
                            Resource.model_validate(
                                {
                                    "id": r.chunk.resource_id,
                                    "name": r.chunk.title,
                                    "type": r.type,
                                }
                            )
                        )
                tool.related_resources = related_resources
                span.set_attributes(
                    {
                        "related_resources": json_dumps(
                            [r.model_dump(exclude_none=True) for r in related_resources]
                        )
                    }
                )
        return message

    @classmethod
    def parse_selected_resources(
        cls,
        options: ChatRequestOptions,
    ) -> list[str]:
        tools = ToolDict(options.tools or [])
        if tool := tools.get(cls.PRIVATE_SEARCH_TOOL_NAME):
            if tool.resources:
                all_folders = all(
                    resource.type == PrivateSearchResourceType.FOLDER
                    for resource in tool.resources
                )

                selected_section = "\n".join(
                    [
                        "<selected_private_resources>",
                        json_dumps(
                            [
                                {"title": resource.name or None, "type": resource.type}
                                for resource in tool.resources
                            ]
                        ),
                        "</selected_private_resources>",
                    ]
                )

                if all_folders and tool.related_resources:
                    related_resources_data = [
                        {"title": resource.name or None, "type": resource.type}
                        for resource in tool.related_resources
                    ]

                    suggested_section = "\n".join(
                        [
                            "<system_suggested_private_resources>",
                            json_dumps(related_resources_data),
                            "</system_suggested_private_resources>",
                        ]
                    )

                    return [selected_section + "\n\n" + suggested_section]
                else:
                    return [selected_section]
            elif tool.related_resources:
                return [
                    "\n".join(
                        [
                            "<system_suggested_private_resources>",
                            json_dumps(
                                [
                                    {
                                        "title": resource.name or None,
                                        "type": resource.type,
                                    }
                                    for resource in tool.related_resources
                                ]
                            ),
                            "</system_suggested_private_resources>",
                        ]
                    )
                ]
        return []

    @classmethod
    def parse_selected_tools(cls, attrs: MessageAttrs) -> list[str]:
        tools = [tool.name for tool in attrs.tools or []]
        return [
            "\n".join(
                [
                    "<selected_tools>",
                    json_dumps(
                        {
                            "selected": tools,
                            "disabled": [t for t in ALL_TOOLS if t not in tools],
                        }
                    ),
                    "</selected_tools>",
                ]
            )
        ]

    @classmethod
    def parse_user_query(
        cls,
        query: str,
        attrs: MessageAttrs,
    ) -> str:
        return remove_continuous_break_lines(
            "\n\n".join(
                [
                    "\n".join(["<query>", query, "</query>"]),
                    *cls.parse_selected_resources(attrs),
                    *cls.parse_selected_tools(attrs),
                ]
            )
        )

    @classmethod
    def parse_message(cls, message: MessageDto) -> dict:
        openai_message: dict = message.message
        if openai_message["role"] == "user" and message.attrs:
            return openai_message | {
                "content": cls.parse_user_query(
                    message.message["content"], message.attrs
                )
            }
        return openai_message

    @classmethod
    def parse_context(cls, attrs: MessageAttrs) -> str:
        return remove_continuous_break_lines(
            "\n\n".join(
                [
                    *cls.parse_selected_resources(attrs),
                    *cls.parse_selected_tools(attrs),
                ]
            )
        )

    @classmethod
    def message_dtos_to_openai_messages(
        cls, dtos: list[MessageDto]
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []

        for dto in dtos:
            message = dto.message
            if (
                message["role"] == "user"
                and dto.attrs
                and not (dto.attrs.tool_call or {}).get("decisions")
            ):
                user_context = dto.attrs.user_context or {}
                saved_content = saved_resource_prompt_content(
                    message.get("content"), user_context
                )
                if saved_content is not None:
                    message = {**message, "content": saved_content}
                elif user_context:
                    message = {
                        **message,
                        "content": "\n".join(
                            [
                                "<user_context_json>",
                                json_dumps(user_context),
                                "</user_context_json>",
                                message.get("content") or "",
                            ]
                        ),
                    }
            messages.append(message)
            if dto.message["role"] == "user" and dto.attrs:
                if (dto.attrs.tool_call or {}).get("decisions", []):
                    continue
                messages.append(
                    {"role": "system", "content": cls.parse_context(dto.attrs)}
                )

        return messages

    @classmethod
    def compatible_history(
        cls, dtos: list[MessageDto], available_tool_names: Collection[str]
    ) -> list[MessageDto]:
        """Return the history view that only uses tools available to this turn.

        Drops tool calls the current agent cannot execute and their results, as
        well as dangling calls and orphan results, so the model never receives
        tool protocol it cannot round-trip. Assistant text and reasoning are
        kept. The input DTOs are not modified.
        """
        available = set(available_tool_names)
        result_ids: set[str] = set()
        for dto in dtos:
            if dto.message.get("role") == "tool":
                tool_call_id = dto.message.get("tool_call_id")
                if tool_call_id is not None:
                    result_ids.add(str(tool_call_id))

        kept_call_ids: set[str] = set()
        for dto in dtos:
            if dto.message.get("role") != "assistant":
                continue
            for tool_call in dto.message.get("tool_calls") or []:
                call_id = tool_call.get("id")
                function_name = (tool_call.get("function") or {}).get("name")
                if (
                    call_id is not None
                    and str(call_id) in result_ids
                    and function_name in available
                ):
                    kept_call_ids.add(str(call_id))

        compatible: list[MessageDto] = []
        for dto in dtos:
            message = dto.message
            role = message.get("role")
            if role == "tool":
                tool_call_id = message.get("tool_call_id")
                if tool_call_id is not None and str(tool_call_id) in kept_call_ids:
                    compatible.append(dto)
                continue
            if role != "assistant" or not message.get("tool_calls"):
                compatible.append(dto)
                continue
            kept_calls = [
                tool_call
                for tool_call in message["tool_calls"]
                if tool_call.get("id") is not None
                and str(tool_call.get("id")) in kept_call_ids
            ]
            if len(kept_calls) == len(message["tool_calls"]):
                compatible.append(dto)
                continue
            if (
                not kept_calls
                and not message.get("content")
                and not message.get("reasoning_content")
            ):
                continue
            new_message = dict(message)
            if kept_calls:
                new_message["tool_calls"] = kept_calls
            else:
                new_message.pop("tool_calls", None)
            compatible.append(dto.model_copy(update={"message": new_message}))
        return compatible


class BaseSearchableAgent(BaseStreamable, ABC):
    def __init__(self, config: GrimoireAgentConfig):
        self.backend_base_url = os.getenv("OBW_BACKEND_BASE_URL")
        self.relevance = RelevanceChecker(config.tools.relevance)
        self.knowledge_database_retriever = ResourceSearch(
            config=config.vector, relevance=self.relevance
        )
        self.web_search_retriever = WebSearch(
            searxng=config.tools.searxng,
            bing_search=config.tools.bing_search,
            deepseek_search=config.tools.deepseek_search,
            relevance=self.relevance,
        )

        self.reranker: Reranker = Reranker(config.tools.reranker)

        self.retriever_mapping: dict[str, BaseRetriever] = {
            each.name: each
            for each in [self.knowledge_database_retriever, self.web_search_retriever]
        }

        self.all_tools: list[dict] = [
            retriever.get_schema() for retriever in self.retriever_mapping.values()
        ]
        assert all(t in self.retriever_mapping for t in ALL_TOOLS), (
            "All tools must be registered in retriever mapping."
        )

    async def aclose(self):
        await self.relevance.aclose()

    def _visible_client(
        self, options: ChatRequestOptions, tool
    ) -> BackendVisibleBaseClient | None:
        user_id = getattr(options, "user_id", None)
        share_id = getattr(options, "share_id", None)
        if share_id and not user_id:
            return BackendVisibleBaseClient()
        namespace_id = getattr(tool, "namespace_id", None) or getattr(
            options, "namespace_id", None
        )
        if not user_id or not namespace_id or not self.backend_base_url:
            return None
        return BackendVisibleClient(
            base_url=self.backend_base_url,
            user_id=user_id,
            namespace_id=namespace_id,
        )

    def get_tool_executor(
        self,
        options: ChatRequestOptions,
        trace_info: TraceInfo,
        wrap_reranker: bool = True,
    ) -> ToolExecutor:
        tool_executor_config_list: list[ToolExecutorConfig] = []
        for tool in options.tools or []:
            extra = {}
            if tool.name == "private_search":
                extra["backend_client"] = self._visible_client(options, tool)
            tool_executor_config_list.append(
                self.retriever_mapping[tool.name].get_tool_executor_config(
                    tool,
                    trace_info=trace_info.get_child(tool.name),
                    **extra,
                )
            )

        if options.merge_search:
            tool_executor_config_list = [
                get_tool_executor_config(tool_executor_config_list, self.reranker)
            ]
        elif wrap_reranker:
            for tool_executor_config in tool_executor_config_list:
                tool_executor_config["func"] = self.reranker.wrap(
                    func=tool_executor_config["func"],
                    trace_info=trace_info.get_child("reranker"),
                )

        tool_executor_config: dict = {c["name"]: c for c in tool_executor_config_list}
        tool_executor = ToolExecutor(tool_executor_config)
        return tool_executor


def get_private_search_tool(agent_request: AgentRequest) -> PrivateSearchTool | None:
    for tool in agent_request.tools or []:
        if isinstance(tool, PrivateSearchTool):
            return tool
    return None


class Agent(BaseSearchableAgent):
    def __init__(self, config: GrimoireAgentConfig, system_prompt_template_name: str):
        super().__init__(config)
        self.openai = config.grimoire.openai

        self.max_tool_rounds = config.max_tool_rounds
        self.loop_guard_config = config.loop_guard
        self.template_parser = TemplateParser(
            base_dir=str(files("wizard_common") / "resources" / "prompt_templates")
        )
        self.system_prompt_template = self.template_parser.get_template(
            system_prompt_template_name
        )
        self.tool_loop_fallback_template = self.template_parser.get_template(
            "tool_loop_fallback.j2"
        )

        self.custom_tool_call: bool | None = config.grimoire.custom_tool_call

    @classmethod
    def has_function(cls, tools: list[dict] | None, function_name: str) -> bool:
        for tool in tools or []:
            if tool.get("function", {}).get("name", {}) == function_name:
                return True
        return False

    @classmethod
    def yield_complete_message(
        cls, message: dict, attrs: dict | None = None
    ) -> Iterable[ChatResponse]:
        yield ChatBOSResponse.model_validate({"role": message["role"]})
        yield ChatDeltaResponse.model_validate(
            {"message": message} | ({"attrs": attrs} if attrs else {})
        )
        yield ChatEOSResponse()

    def _guard_tool_calls(
        self,
        tool_calls: list[dict],
        guard: LoopGuard,
        round_index: int,
        over_limit: bool,
    ) -> tuple[list[tuple[dict, GuardDecision]], list[tuple[dict, GuardDecision]]]:
        execute: list[tuple[dict, GuardDecision]] = []
        skipped: list[tuple[dict, GuardDecision]] = []
        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            decision = guard.decide(
                tool_call_id=str(tool_call.get("id") or ""),
                name=str(function.get("name") or ""),
                args=function.get("arguments"),
                round_index=round_index,
                over_limit=over_limit,
            )
            target = (
                execute
                if decision.action in (GuardAction.EXECUTE, GuardAction.WARN)
                else skipped
            )
            target.append((tool_call, decision))
        return execute, skipped

    def _record_guard_result(
        self,
        guard: LoopGuard,
        message_dto: MessageDto,
        decisions: dict[str, GuardDecision],
    ) -> None:
        tool_call_id = str(message_dto.message.get("tool_call_id") or "")
        decision = decisions.get(tool_call_id)
        if decision is None:
            return
        attrs = message_dto.attrs
        attrs_dict = attrs.model_dump(exclude_none=True) if attrs else None
        changed = guard.record_result(
            tool_call_id, message_dto.message.get("content"), attrs_dict
        )
        failed = bool(
            attrs and attrs.tool_call and attrs.tool_call.get("status") == "failed"
        )
        content = message_dto.message.get("content")
        if (
            decision.action is GuardAction.WARN
            and not changed
            and not failed
            and isinstance(content, str)
        ):
            message_dto.message["content"] = (
                content + "\n\n" + render_guard_warn_note(decision)
            )

    def _guard_tool_message(self, decision: GuardDecision) -> MessageDto:
        return MessageDto.model_validate(
            {
                "message": {
                    "role": "tool",
                    "tool_call_id": decision.tool_call_id,
                    "content": render_guard_model_note(decision),
                },
                "attrs": {"tool_call": {"status": "stopped"}},
            }
        )

    async def _yield_guard_tool(
        self, tool_call: dict, decision: GuardDecision, lang: str | None
    ):
        visible = MessageDto.model_validate(
            {
                "message": {
                    "role": "tool",
                    "tool_call_id": decision.tool_call_id,
                    "content": render_guard_user_text(decision, lang),
                },
                "attrs": {
                    "tool_call": {
                        "status": "stopped",
                        "reason": (
                            decision.reason.value
                            if decision.reason is not None
                            else None
                        ),
                    }
                },
            }
        )
        yield ChatBOSResponse(role="tool")
        yield ChatDeltaResponse.model_validate(visible.model_dump(exclude_none=True))
        yield ChatEOSResponse()

    def _loop_guard_telemetry(
        self,
        guard: LoopGuard,
        stop_reason: str,
        stop_tool_name: str | None,
        tool_rounds: int,
    ) -> dict:
        telemetry = guard.telemetry(tool_rounds)
        if telemetry is not None:
            return telemetry
        return compose_loop_guard_telemetry(
            stop_reason,
            stop_tool_name,
            tool_rounds,
            blocked_count=guard.blocked_count,
        )

    async def _close_forced_assistant(
        self, message_dto: MessageDto, lang: str | None, reason: str | None = None
    ):
        message = message_dto.message
        if not message.get("tool_calls") and str(message.get("content") or "").strip():
            return
        content = str(message.get("content") or "").strip()
        if not content:
            content = self.template_parser.render_template(
                self.tool_loop_fallback_template,
                lang=lang or "简体中文",
                reason=reason,
            )
            yield ChatDeltaResponse.model_validate({"message": {"content": content}})
        message["content"] = content
        message.pop("tool_calls", None)

    async def chat(
        self,
        messages: list[dict[str, str]],
        enable_thinking: bool | None = None,
        tools: list[dict] | None = None,
        *,
        level: str | None = None,
        edition: str = "basic",
        trace_info: TraceInfo | None = None,
        tps_calculator: TPSCalculator | None = None,
        message_attrs: dict | None = None,
    ) -> AsyncIterable[ChatResponse | MessageDto]:
        chunks: list[dict] = []
        with tracer.start_as_current_span("agent.chat") as span:
            assistant_message: dict = {"role": "assistant"}

            if trace_info:
                trace_info.debug(
                    {
                        "messages": messages,
                        "enable_thinking": enable_thinking,
                        "level": level,
                        "tools": tools,
                    }
                )

            kwargs: dict = {}
            openai = self.openai.get_config("large", default=self.openai.default)
            if level is not None:
                models = get_thinking_models()
                if models is None:
                    raise ValueError("Thinking levels are not configured")
                openai, kwargs = models.select(edition, level).resolve(openai)
            elif enable_thinking is not None:
                if large_thinking := self.openai.get_config(
                    "large", thinking=True, default=None
                ):
                    if enable_thinking:
                        openai = large_thinking
                else:
                    kwargs["extra_body"] = {"enable_thinking": enable_thinking}
            if tools:
                kwargs["tools"] = tools

            with tracer.start_as_current_span("agent.chat.openai") as openai_span:
                start_time: float = time.time()
                ttft: float = -1.0
                tps_calculator = tps_calculator or TPSCalculator()
                last_metrics_time = time.monotonic()
                last_metrics_tokens = tps_calculator.total

                headers = {}
                propagate.inject(headers)
                if trace_info:
                    headers = headers | {"X-Request-Id": trace_info.request_id}

                openai_response: AsyncStream[ChatCompletionChunk] = await openai.chat(
                    messages=messages,
                    stream=True,
                    extra_headers=headers if headers else None,
                    **kwargs,
                )

                try:
                    yield ChatBOSResponse(role="assistant")

                    async for chunk in openai_response:
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        chunks.append(chunk.model_dump(exclude_none=True))
                        if ttft < 0:
                            ttft = time.time() - start_time
                            openai_span.set_attribute("ttft", ttft)

                        if delta.tool_calls:
                            tool_call: ChoiceDeltaToolCall = delta.tool_calls[0]
                            if tool_call.index + 1 > len(
                                assistant_message.get("tool_calls", [])
                            ):
                                assistant_message.setdefault("tool_calls", []).append(
                                    {}
                                )
                            if tool_call.id:
                                assistant_message["tool_calls"][tool_call.index][
                                    "id"
                                ] = tool_call.id
                            if tool_call.type:
                                assistant_message["tool_calls"][tool_call.index][
                                    "type"
                                ] = tool_call.type
                            if tool_call.function:
                                function = tool_call.function
                                function_dict: dict = assistant_message["tool_calls"][
                                    tool_call.index
                                ].setdefault("function", {})
                                if function.name:
                                    function_dict["name"] = (
                                        function_dict.get("name", "") + function.name
                                    )
                                if function.arguments:
                                    function_dict["arguments"] = (
                                        function_dict.get("arguments", "")
                                        + function.arguments
                                    )

                        for key in ["content", "reasoning_content"]:
                            if hasattr(delta, key) and (v := getattr(delta, key)):
                                assistant_message[key] = (
                                    assistant_message.get(key, "") + v
                                )
                                yield ChatDeltaResponse.model_validate(
                                    {"message": {key: v}}
                                )
                        if (
                            delta.content
                            or getattr(delta, "reasoning_content", None)
                            or delta.tool_calls
                        ):
                            await tps_calculator.count()
                            if time.monotonic() - last_metrics_time >= 1:
                                yield ChatMetricsResponse(
                                    tps=await tps_calculator.tps(),
                                    tokens=tps_calculator.total,
                                )
                                last_metrics_time = time.monotonic()
                                last_metrics_tokens = tps_calculator.total
                finally:
                    await openai_response.close()

            if tps_calculator.total > last_metrics_tokens:
                yield ChatMetricsResponse(
                    tps=await tps_calculator.tps(), tokens=tps_calculator.total
                )

            if tool_calls := assistant_message.get("tool_calls"):
                yield ChatDeltaResponse.model_validate(
                    {"message": {"tool_calls": tool_calls}}
                )

            if message_attrs:
                yield ChatDeltaResponse.model_validate(
                    {"message": {}, "attrs": message_attrs}
                )

            yield ChatEOSResponse()
            span.set_attributes(
                {
                    "model": openai.model,
                    "messages": json_dumps(messages),
                    "assistant_message": json_dumps(assistant_message),
                }
            )
            yield MessageDto.model_validate({"message": assistant_message})

    async def astream(
        self, trace_info: TraceInfo, agent_request: AgentRequest
    ) -> AsyncIterable[ChatResponse]:
        links = CitationLinks(
            agent_request.lang, CitationRegistry(agent_request.messages or ())
        )
        async with aclosing(
            self._astream(trace_info, agent_request, links.registry)
        ) as stream:
            async for frame in stream:
                for response in links.process(frame):
                    yield response

    async def _astream(
        self,
        trace_info: TraceInfo,
        agent_request: AgentRequest,
        registry: CitationRegistry,
    ) -> AsyncIterable[ChatResponse]:
        """
        Process the agent request and yield responses as they are generated.

        1. Initialize the tool executor with the tools specified in the agent request.
        2. Prepare the initial messages, including the system prompt if no messages are provided.
        3. Append the user query to the messages.
        4. Continuously chat with the OpenAI API until the assistant's response is complete.
        5. If tool calls are present in the assistant's response, execute them using the tool executor.

        :param trace_info: Trace information for logging and debugging.
        :param agent_request: The request containing the user's query and tools to be used.
        :return: An async iterable of ChatResponse objects.
        """
        with tracer.start_as_current_span("agent.astream") as span:
            record_agent_request(span, agent_request)
            trace_info.info(
                {
                    "request": agent_request.model_dump(
                        exclude_none=True, exclude={"share_access_token"}
                    )
                }
            )

            tool_executor = self.get_tool_executor(agent_request, trace_info=trace_info)
            tool_executor.registry = registry
            messages: list[MessageDto] = agent_request.messages or []

            if not messages:
                all_tools = self.all_tools
                if agent_request.merge_search:
                    all_tools = [
                        BaseRetriever.generate_schema(
                            "search", get_merged_description(all_tools)
                        )
                    ]

                assert all_tools, "all_tools must not be empty"

                system_message: dict = {
                    "role": "system",
                    "content": "\n".join(
                        [
                            "# Meta info\n",
                            f"- User's preference response language: {agent_request.lang or '简体中文'}",
                        ]
                    ),
                }

                for r in self.yield_complete_message(system_message):
                    yield r

                messages.append(MessageDto.model_validate({"message": system_message}))

            if messages[-1].message["role"] != "user":
                user_attrs: dict = agent_request.model_dump(
                    exclude_none=True, mode="json"
                )
                private_search_tool = get_private_search_tool(agent_request)
                if private_search_tool:
                    user_attrs.setdefault("user_context", {})["selected_resources"] = [
                        r.name for r in private_search_tool.resources
                    ]
                user_message: MessageDto = MessageDto.model_validate(
                    {
                        "message": {"role": "user", "content": agent_request.query},
                        "attrs": user_attrs,
                    }
                )
                messages.append(user_message)
                for r in self.yield_complete_message(user_message.message, user_attrs):
                    yield r
            await UserQueryPreprocessor.with_related_resources_(
                messages[-1], tool_executor.config
            )

            if agent_request.query_persisted and messages[-1].attrs:
                yield ChatQueryAttrsResponse(attrs=messages[-1].attrs)

            history_len = len(messages)
            history_view = UserQueryPreprocessor.compatible_history(
                messages[:history_len], tool_executor.config.keys()
            )

            system_prompt: str = self.template_parser.render_template(
                self.system_prompt_template
            )
            guard = LoopGuard(self.loop_guard_config)
            tool_rounds = 0
            force_final = False
            stop_reason = "completed"
            stop_tool_name: str | None = None
            loop_guard_telemetry: dict | None = None
            tps_calculator = TPSCalculator()
            try:
                while True:
                    held_eos: ChatEOSResponse | None = None
                    held_tool_delta: ChatDeltaResponse | None = None
                    chat_system_prompt = system_prompt
                    chat_message_attrs: dict | None = None
                    if force_final:
                        loop_guard_telemetry = self._loop_guard_telemetry(
                            guard, stop_reason, stop_tool_name, tool_rounds
                        )
                        chat_message_attrs = {
                            "context": {"loop_guard": loop_guard_telemetry}
                        }
                        chat_system_prompt = (
                            system_prompt
                            + "\n\n"
                            + render_loop_stop_instruction(stop_reason)
                        )
                    chat_stream = self.chat(
                        messages=[
                            {"role": "system", "content": chat_system_prompt},
                            *UserQueryPreprocessor.message_dtos_to_openai_messages(
                                [*history_view, *messages[history_len:]]
                            ),
                        ],
                        enable_thinking=agent_request.enable_thinking,
                        level=agent_request.level,
                        edition=agent_request.edition or "basic",
                        tools=None if force_final else tool_executor.tools,
                        trace_info=trace_info,
                        tps_calculator=tps_calculator,
                        message_attrs=chat_message_attrs,
                    )
                    async with aclosing(chat_stream):
                        async for chunk in chat_stream:
                            if isinstance(chunk, MessageDto):
                                messages.append(chunk)
                            elif isinstance(chunk, ChatEOSResponse):
                                held_eos = chunk
                            elif (
                                isinstance(chunk, ChatDeltaResponse)
                                and chunk.message.tool_calls
                            ):
                                held_tool_delta = chunk
                            elif isinstance(chunk, ChatBaseResponse):
                                yield chunk
                            else:
                                raise ValueError(
                                    f"Unexpected chunk type: {type(chunk)}"
                                )
                    tool_calls = messages[-1].message.get("tool_calls") or []
                    if force_final or not tool_calls:
                        if force_final:
                            async for chunk in self._close_forced_assistant(
                                messages[-1], agent_request.lang, stop_reason
                            ):
                                yield chunk
                        else:
                            stop_reason = "completed"
                            if held_tool_delta is not None:
                                yield held_tool_delta
                        if held_eos is not None:
                            yield held_eos
                        break
                    if held_tool_delta is not None:
                        yield held_tool_delta
                    if held_eos is not None:
                        yield held_eos
                    tool_rounds += 1
                    over_limit = tool_rounds > self.max_tool_rounds
                    execute, skipped = self._guard_tool_calls(
                        tool_calls, guard, tool_rounds, over_limit
                    )
                    stop_decisions = [
                        decision
                        for _, decision in skipped
                        if decision.action is GuardAction.STOP
                    ]
                    if over_limit:
                        stop_reason = "round_limit"
                        if stop_tool_name is None and skipped:
                            stop_tool_name = skipped[0][1].tool_name
                    elif stop_decisions:
                        last_stop = stop_decisions[-1]
                        stop_reason = (
                            last_stop.reason.value
                            if last_stop.reason is not None
                            else GuardReason.DUPLICATE.value
                        )
                    if execute:
                        assistant_message = messages[-1].message
                        saved_calls = assistant_message["tool_calls"]
                        assistant_message["tool_calls"] = [
                            tool_call for tool_call, _ in execute
                        ]
                        decisions = {
                            decision.tool_call_id: decision for _, decision in execute
                        }
                        try:
                            async for chunk in tool_executor.astream(
                                messages,
                                trace_info=trace_info.get_child("tool_executor"),
                            ):
                                if isinstance(chunk, MessageDto):
                                    messages.append(chunk)
                                    self._record_guard_result(guard, chunk, decisions)
                                elif isinstance(chunk, ChatBaseResponse):
                                    yield chunk
                                else:
                                    raise ValueError(
                                        f"Unexpected chunk type: {type(chunk)}"
                                    )
                        finally:
                            assistant_message["tool_calls"] = saved_calls
                    for tool_call, decision in skipped:
                        async for chunk in self._yield_guard_tool(
                            tool_call, decision, agent_request.lang
                        ):
                            yield chunk
                        messages.append(self._guard_tool_message(decision))
                    force_final = over_limit or bool(stop_decisions)
            except asyncio.CancelledError:
                stop_reason = "cancelled"
                raise
            finally:
                span.set_attribute("agent.tool_rounds", tool_rounds)
                span.set_attribute("agent.stop_reason", stop_reason)
                span.set_attribute(
                    "agent.loop_guard.blocked_count", guard.blocked_count
                )
                if loop_guard_telemetry is not None and stop_reason != "cancelled":
                    for key in (
                        "stop_reason",
                        "tool_name",
                        "repeat_count",
                        "cycle_length",
                        "detail",
                    ):
                        value = loop_guard_telemetry.get(key)
                        if value is not None:
                            span.set_attribute(f"agent.loop_guard.{key}", value)
