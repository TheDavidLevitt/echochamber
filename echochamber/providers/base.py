"""Base LLM Provider interface."""

import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class ToolDef:
    """A tool the model may call, described provider-agnostically."""
    name: str
    description: str
    parameters: dict  # JSON Schema for the arguments object


@dataclass
class ToolCall:
    """A tool invocation requested by the model."""
    id: str
    name: str
    arguments: dict


@dataclass
class Message:
    """A single message in a conversation.

    Roles: "system", "user", "assistant", or "tool" (a tool result being
    returned to the model; set tool_call_id to the ToolCall it answers).
    """
    role: str
    content: str
    name: Optional[str] = None  # Speaker name for multi-agent contexts
    tool_calls: list = field(default_factory=list)  # ToolCalls on assistant messages
    tool_call_id: Optional[str] = None  # Set on role="tool" result messages


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""
    content: str
    model: str
    usage: Optional[dict] = None  # token counts if available
    raw_response: Optional[dict] = None  # provider-specific data
    tool_calls: list = field(default_factory=list)  # ToolCalls requested by the model
    latency_ms: Optional[float] = None


def _spend_gated(fn):
    """Route a provider's complete() through the spending gate (echochamber.spend)."""
    @functools.wraps(fn)
    def complete(self, *args, **kwargs):
        from ..spend import guarded_call  # late import: spend imports core, which imports providers
        return guarded_call(self, fn, args, kwargs)
    complete._spend_gated = True
    return complete


class LLMProvider(ABC):
    """Abstract base class for LLM providers.

    Every subclass's complete() is wrapped automatically (see
    __init_subclass__), so every model call is priced and checked against the
    daily spending cap before it is sent. A provider that costs nothing (a
    local model) sets ``paid = False``.
    """

    # Whether complete() honors the tools/tool_choice arguments. Providers
    # that leave this False are driven via the [SEARCH:]/sentinel fallback.
    supports_tools: bool = False

    # Whether calls cost money. Paid calls are priced, capped and recorded.
    paid: bool = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        fn = cls.__dict__.get("complete")
        if fn is not None and not getattr(fn, "_spend_gated", False) \
                and not getattr(fn, "__isabstractmethod__", False):
            cls.complete = _spend_gated(fn)

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        tools: Optional[list[ToolDef]] = None,
        tool_choice: Optional[str] = None,
        on_delta: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        """
        Generate a completion from the LLM.

        Args:
            messages: Conversation history
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            tools: Tools the model may call (ignored if supports_tools is False)
            tool_choice: Name of a tool the model must call
            on_delta: Called with each text fragment as it streams. Providers
                stream when possible (text-only calls) and fall back to a
                normal request otherwise; the returned LLMResponse is complete
                either way.

        Returns:
            Normalized LLMResponse
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name for logging."""
        pass
