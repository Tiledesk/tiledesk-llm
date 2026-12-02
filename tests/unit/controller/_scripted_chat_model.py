"""A fake chat model that streams like a real provider: text tokens, tool-call chunks and usage.

langchain's GenericFakeChatModel drops tool_calls when streaming, so an agent driven by it never calls
a tool in astream(). This one replays scripted AIMessages in both ainvoke and astream.
"""
import json
from typing import Iterator, List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import PrivateAttr


class ScriptedChatModel(BaseChatModel):
    script: List[AIMessage]
    _turn: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self) -> AIMessage:
        msg = self.script[self._turn]
        self._turn += 1
        return msg

    @staticmethod
    def _usage(msg: AIMessage) -> dict:
        n = max(1, len(str(msg.content).split()))
        return {"input_tokens": 100, "output_tokens": n, "total_tokens": 100 + n}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self._next()
        out = AIMessage(content=msg.content, tool_calls=msg.tool_calls, usage_metadata=self._usage(msg))
        return ChatResult(generations=[ChatGeneration(message=out)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        msg = self._next()
        words = str(msg.content).split(" ")
        for i, word in enumerate(words):
            token = word + (" " if i < len(words) - 1 else "")
            if token:
                yield ChatGenerationChunk(message=AIMessageChunk(content=token))
        tool_chunks = [{"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": i}
                       for i, tc in enumerate(msg.tool_calls or [])]
        yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=tool_chunks,
                                                         usage_metadata=self._usage(msg)))
