"""A fake model for structured output: no network, no key, the same answers every run.

LangChain's fake chat models don't support `with_structured_output`. This one does: it replies from a script, and
behaves like a real model called with `include_raw=True`: an answer that fits the schema comes back in "parsed", one
that doesn't comes back as a "parsing_error". A script entry that is an exception is raised, which is how tests
simulate provider failures.
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import GenericFakeChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ValidationError


class StructuredFake(GenericFakeChatModel):
    script: list[dict[str, Any] | Exception] = []  # noqa: RUF012 - pydantic field, replaced per instance below
    received: list[list[BaseMessage]] = []  # noqa: RUF012

    def __init__(self, replies: Sequence[dict[str, Any] | Exception]) -> None:
        super().__init__(messages=iter([]))
        self.script = list(replies)
        self.received = []

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,  # noqa: ANN401 - LangChain's signature
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        assert include_raw, "the code under test reads 'parsed', 'parsing_error' and 'raw'"
        assert isinstance(schema, type)
        assert issubclass(schema, BaseModel)
        model_class = schema

        def reply(messages: LanguageModelInput) -> dict[str, Any]:
            assert isinstance(messages, list), "the code under test sends a list of messages"
            self.received.append([m for m in messages if isinstance(m, BaseMessage)])
            if not self.script:
                raise RuntimeError("StructuredFake: the script ran out of replies")
            answer = self.script.pop(0)
            if isinstance(answer, Exception):
                raise answer
            raw = AIMessage(content=str(answer))
            try:
                return {"raw": raw, "parsed": model_class.model_validate(answer), "parsing_error": None}
            except ValidationError as error:
                return {"raw": raw, "parsed": None, "parsing_error": error}

        return RunnableLambda(reply)


def item(kind: str = "question", **fields: Any) -> dict[str, Any]:  # noqa: ANN401 - any field value
    """One item of an analysis; quote and confidence default to values that pass for the message 'Hello there'."""
    return {"kind": kind, "summary": "The sender says hello.", "quotes": ["Hello"], "confidence": "high", **fields}


def analysis(*items: dict[str, Any]) -> dict[str, Any]:
    return {"items": list(items) or [item()]}
