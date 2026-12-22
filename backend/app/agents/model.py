"""The chat model for agents: LangChain's OpenAI client, pointed at Groq."""

from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.llm import REQUEST_TIMEOUT_SECONDS, LLMError

# Agents hit Groq's limit per minute often. The client waits as long as Groq
# asks, up to two minutes. If Groq asks for longer, it gives up straight away.
MAX_RETRIES = 4


class GroqChat(ChatOpenAI):
    """Keeps the model's thoughts, which LangChain otherwise throws away.

    Groq sends them in a "reasoning" field that OpenAI's own API doesn't have.
    """

    def _create_chat_result(self, response, generation_info=None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, data["choices"]):
            thought = choice["message"].get("reasoning") or ""
            generation.message.additional_kwargs["reasoning"] = thought
        return result


def chat_model() -> GroqChat:
    settings = get_settings()
    if not settings.groq_api_key.get_secret_value() or not settings.chat_model:
        raise LLMError("GROQ_API_KEY or CHAT_MODEL is not set in .env")
    return GroqChat(
        model=settings.chat_model,
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        use_responses_api=False,
    )
