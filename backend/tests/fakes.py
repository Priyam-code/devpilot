"""Fake replies from Groq, for the groq fixture in conftest.py."""

import json

KEY = "fake-groq-key"

# A reply from the embedding model
VECTOR = 200, {
    "object": "list",
    "model": "embed-model",
    "data": [{"object": "embedding", "index": 0, "embedding": [1.0] + [0.0] * 767}],
    "usage": {"prompt_tokens": 7, "total_tokens": 7},
}


def says(content=None, reasoning=None, calls=()):
    """A reply from the chat model. calls is a list of (tool, arguments)."""
    message = {"role": "assistant", "content": content, "reasoning": reasoning}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call{n}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
            for n, (name, args) in enumerate(calls)
        ]
    return 200, {
        "id": "1",
        "object": "chat.completion",
        "created": 1,
        "model": "chat-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def error(status, code, **extra):
    return status, {"error": {"message": f"{code} {KEY}", "code": code} | extra}
