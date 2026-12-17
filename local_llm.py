"""LangChain chat model backed by Ollama's native /api/chat (think disabled)."""

from __future__ import annotations

from typing import Any, Iterator, List, Optional

import requests
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


def _to_ollama_role(message: BaseMessage) -> str:
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    return "user"


class LocalOllamaChat(BaseChatModel):
    """ChatOpenAI-compatible stand-in that forces think=False for Qwen3.5."""

    model: str = "qwen3.5:9b"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.5
    max_tokens: int = 512
    num_ctx: int = 4096
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    timeout: int = 300
    model_name: str = Field(default="", exclude=True)

    def model_post_init(self, __context: Any) -> None:
        if not self.model_name:
            self.model_name = self.model

    @property
    def _llm_type(self) -> str:
        return "local-ollama-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx,
        }

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            "num_ctx": self.num_ctx,
        }
        if self.top_p is not None:
            options["top_p"] = self.top_p
        if self.top_k is not None:
            options["top_k"] = self.top_k
        if stop:
            options["stop"] = stop

        payload = {
            "model": self.model,
            "messages": [
                {"role": _to_ollama_role(m), "content": str(m.content)} for m in messages
            ],
            "stream": False,
            "think": False,
            "options": options,
        }

        url = self.base_url.rstrip("/") + "/api/chat"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Ollama is not reachable at {url}. Start it and run `ollama pull {self.model}`."
            ) from exc
        if not response.ok:
            raise RuntimeError(
                f"Ollama HTTP {response.status_code} for `{self.model}`: {response.text}"
            )

        data = response.json()
        text = data.get("message", {}).get("content", "")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGeneration]:
        yield self._generate(messages, stop=stop, run_manager=run_manager, **kwargs).generations[0]
