"""The chat model for agents: LangChain's OpenAI client, pointed at Groq."""

from langchain_core.messages import convert_to_openai_messages
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from app import tracing, usage
from app.config import get_settings
from app.llm import REQUEST_TIMEOUT_SECONDS, LLMError

# Agents hit Groq's limit per minute often. The client waits as long as Groq
# asks, up to two minutes. If Groq asks for longer, it gives up straight away.
MAX_RETRIES = 4


class GroqChat(ChatOpenAI):
    """Traces every call, and keeps the model's thoughts.

    LangChain otherwise throws the thoughts away. Groq sends them in a "reasoning"
    field that OpenAI's own API doesn't have.
    """

    def _generate(self, messages, *args, **kwargs) -> ChatResult:
        with tracing.span(
            "chat",
            "generation",
            model=self.model_name,
            input=lambda: convert_to_openai_messages(messages),
        ) as step:
            result = super()._generate(messages, *args, **kwargs)
            reply = result.generations[0].message
            step.update(
                output=lambda: {
                    **convert_to_openai_messages(reply),
                    "reasoning": reply.additional_kwargs["reasoning"],
                },
                usage=(result.llm_output or {}).get("token_usage"),
            )
        return result

    def _create_chat_result(self, response, generation_info=None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, data["choices"]):
            thought = choice["message"].get("reasoning") or ""
            generation.message.additional_kwargs["reasoning"] = thought
        return result


def chat_model() -> GroqChat:
    return _groq_chat("CHAT_MODEL", get_settings().chat_model)


def subagent_model() -> GroqChat:
    return _groq_chat("SUBAGENT_MODEL", get_settings().subagent_model)


def _groq_chat(name: str, model: str) -> GroqChat:
    settings = get_settings()
    if not settings.groq_api_key.get_secret_value() or not model:
        raise LLMError(f"GROQ_API_KEY or {name} is not set in .env")
    return GroqChat(
        model=model,
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        http_client=usage.http_client("groq"),
        use_responses_api=False,
    )
