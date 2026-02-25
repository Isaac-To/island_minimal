from openai import OpenAI
import json
from typing import Any, Dict

from config import parameters


def create_client() -> OpenAI:
    """Instantiate and return the OpenAI client using parameters from config."""
    return OpenAI(
        api_key=parameters["AI_API_KEY"],
        base_url=parameters["AI_ENDPOINT"],
    )


def parse_func_args(message: Any) -> Dict[str, Any]:
    """Utility to extract arguments from a ChatCompletion message's function_call.

    The OpenAI SDK may provide the `arguments` as either a JSON string or a
    dictionary. This helper returns a cleaned python dict. If parsing fails it
    returns an empty dict.
    """
    func_call = getattr(message, "function_call", None)
    raw = getattr(func_call, "arguments", {}) if func_call else {}
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw else {}
        except Exception:
            return {}
    if isinstance(raw, dict):
        return raw
    return {}


def extract_message_content(message: Any) -> str:
    """Extract the textual content of a ChatCompletion response whether it
    comes via a function call or plain text output."""
    if getattr(message, "function_call", None):
        args = parse_func_args(message)
        return args.get("content", "")
    return getattr(message, "content", "") or ""
