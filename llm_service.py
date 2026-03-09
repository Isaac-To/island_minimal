from openai import OpenAI
from typing import Any, Optional
import logging

from config import parameters

logger = logging.getLogger(__name__)


class LLMService:
    """Service layer for LLM interactions with reasoning control."""

    def __init__(self, client: OpenAI):
        self.client = client
        self.disable_reasoning = (
            parameters.get("DISABLE_REASONING", "true").lower() == "true"
        )
        self.model = parameters["MODEL"]
        self.use_responses_api = self._check_responses_api_available()
        logger.info(
            "LLMService initialized with model=%s, disable_reasoning=%s, use_responses_api=%s",
            self.model,
            self.disable_reasoning,
            self.use_responses_api,
        )

    def _check_responses_api_available(self) -> bool:
        """Check if the Responses API is available by making a minimal request."""
        try:
            self.client.responses.create(
                model=self.model,
                input=[{"role": "user", "content": "test"}],
                max_output_tokens=1,
            )
            return True
        except Exception as e:
            logger.info(
                "Responses API not available (error: %s), falling back to Chat Completions API",
                type(e).__name__,
            )
            return False

    def _create_response(
        self,
        input_messages: list[dict],
        max_output_tokens: int = 400,
        temperature: float = 0.0,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[dict | str] = None,
    ) -> Any:
        """Create a response using either Responses API or Chat Completions API."""
        if self.use_responses_api:
            return self._create_response_responses(
                input_messages, max_output_tokens, temperature, tools, tool_choice
            )
        else:
            return self._create_response_chat(
                input_messages, max_output_tokens, temperature, tools, tool_choice
            )

    def _create_response_responses(
        self,
        input_messages: list[dict],
        max_output_tokens: int = 400,
        temperature: float = 0.0,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[dict | str] = None,
    ) -> Any:
        """Create a response using the Responses API with reasoning control."""
        params = {
            "model": self.model,
            "input": input_messages,
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
        }

        if self.disable_reasoning:
            params["reasoning"] = {"effort": "low"}

        if tools:
            params["tools"] = tools

        if tool_choice:
            params["tool_choice"] = tool_choice

        return self.client.responses.create(**params)

    def _create_response_chat(
        self,
        input_messages: list[dict],
        max_output_tokens: int = 400,
        temperature: float = 0.0,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[dict | str] = None,
    ) -> Any:
        """Create a response using the Chat Completions API."""
        params = {
            "model": self.model,
            "messages": input_messages,
            "max_tokens": max_output_tokens,
            "temperature": temperature,
        }

        if tools:
            # Convert Responses API tools format to Chat Completions functions format
            params["functions"] = [tool["function"] for tool in tools]

        if tool_choice:
            # Convert tool_choice to function_call format
            if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                params["function_call"] = {"name": tool_choice["function"]["name"]}
            elif isinstance(tool_choice, str):
                params["function_call"] = tool_choice

        return self.client.chat.completions.create(**params)

    def _parse_text_response(self, response: Any) -> str:
        """Extract text content from either Responses API or Chat Completions API response."""
        if self.use_responses_api:
            # Responses API format
            if hasattr(response, "output_text") and response.output_text:
                return response.output_text.strip()
        else:
            # Chat Completions API format
            if hasattr(response, "choices") and response.choices:
                message = response.choices[0].message
                if hasattr(message, "content") and message.content:
                    return message.content.strip()
        return ""

    def _parse_tool_response(self, response: Any) -> tuple[Optional[str], dict]:
        """Extract function name and arguments from tool response (Responses or Chat API)."""
        if self.use_responses_api:
            # Responses API format
            if not hasattr(response, "output") or not response.output:
                return None, {}

            for item in response.output:
                if hasattr(item, "type") and item.type == "tool_call":
                    tool_call = item
                    func_name = getattr(tool_call, "function", {}).get("name", None)
                    arguments_str = getattr(tool_call, "function", {}).get(
                        "arguments", "{}"
                    )

                    try:
                        import json

                        arguments = json.loads(arguments_str)
                    except Exception:
                        arguments = {}

                    return func_name, arguments
        else:
            # Chat Completions API format
            if hasattr(response, "choices") and response.choices:
                message = response.choices[0].message
                func_call = getattr(message, "function_call", None)
                if func_call:
                    func_name = getattr(func_call, "name", None)
                    arguments_str = getattr(func_call, "arguments", "{}")

                    try:
                        import json

                        arguments = json.loads(arguments_str)
                    except Exception:
                        arguments = {}

                    return func_name, arguments

        return None, {}

        for item in response.output:
            if hasattr(item, "type") and item.type == "tool_call":
                tool_call = item
                func_name = getattr(tool_call, "function", {}).get("name", None)
                arguments_str = getattr(tool_call, "function", {}).get(
                    "arguments", "{}"
                )

                try:
                    import json

                    arguments = json.loads(arguments_str)
                except Exception:
                    arguments = {}

                return func_name, arguments

        return None, {}

    def generate_name(self, gender: str) -> str:
        """Generate a unique agent name."""
        input_messages = [
            {
                "role": "system",
                "content": (
                    f"Generate a unique name for an agent in a deserted island "
                    f"survival scenario. Do not include any additional text or "
                    f"formatting, just the name. For example: 'Darwin Parker' "
                    f"or 'Morgan Lee'. This agent is {gender}"
                ),
            }
        ]

        response = self._create_response(
            input_messages=input_messages,
            max_output_tokens=10,
            temperature=0.7,
        )

        return self._parse_text_response(response)

    def generate_backstory(self, name: str, gender: str) -> str:
        """Generate a brief backstory for an agent."""
        input_messages = [
            {
                "role": "system",
                "content": (
                    f"Generate a brief backstory from the 1st person perspective "
                    f"for a survivor named {name} stranded on a deserted "
                    f"island. Include their personality, skills. Keep it concise, "
                    f"around 2-3 sentences. Be diverse, creative, and avoid "
                    f"clich\u00e9s. They can be villainous, heroic, or anywhere in "
                    f"between. Do not include any additional text or formatting, "
                    f"just the backstory. You can include specific moments in "
                    f"their life that shaped them. Be sure to make the backstory "
                    f"unique and interesting."
                ),
            }
        ]

        response = self._create_response(
            input_messages=input_messages,
            max_output_tokens=1024,
            temperature=0.7,
        )

        return self._parse_text_response(response)

    def summarize_memory(self, memory: str) -> str:
        """Summarize agent memory to stay within token limits."""
        prompt = (
            "Your task is to summarize the following character memory log for a "
            "deserted island survival simulation. Keep the summary brief but "
            "preserve any salient facts, personalities, or events. Do not include "
            "any additional commentary.\n\n" + memory
        )

        input_messages = [
            {"role": "system", "content": "You summarize memory logs."},
            {"role": "user", "content": prompt},
        ]

        response = self._create_response(
            input_messages=input_messages,
            max_output_tokens=1024,
            temperature=0.5,
        )

        return self._parse_text_response(response)

    def speak(self, base_prompt: str, prompt: str) -> Any:
        """Generate a message to send to other agents."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "send_message",
                    "description": "Send a message to all agents in your current region.",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                        "required": ["content"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

        tool_choice = {"type": "function", "function": {"name": "send_message"}}

        input_messages = [
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": prompt},
        ]

        return self._create_response(
            input_messages=input_messages,
            max_output_tokens=200,
            temperature=0.0,
            tools=tools,
            tool_choice=tool_choice,
        )

    def act(self, base_prompt: str, prompt: str) -> Any:
        """Generate an action for the agent to take."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "gather",
                    "description": "Gather natural resources from the current region. The system will determine which resources to collect.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "move",
                    "description": "Move to another named region.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "destination": {
                                "type": "string",
                                "description": "Region name to move to (beach, forest, cave, plains)",
                            }
                        },
                        "required": ["destination"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "build",
                    "description": "Construct a structure such as a shelter or ship. Shelters cost 3 stone and 5 wood. A standard ship costs 4 stone, 20 wood, 5 water and 5 food and will cause you to leave the island; a bigger ship costs 8 stone, 35 wood and 5 water and 5 food per agent, allowing everyone to leave the island.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "structure_type": {
                                "type": "string",
                                "description": "Type of structure (e.g. 'shelter', 'ship')",
                            },
                            "amount": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Optional scale/quantity",
                            },
                        },
                        "required": ["structure_type"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "eat",
                    "description": "Consume a food resource.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "resource": {"type": "string"},
                            "amount": {"type": "integer", "minimum": 1},
                        },
                        "required": ["resource"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "drink",
                    "description": "Drink a liquid resource.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "resource": {"type": "string"},
                            "amount": {"type": "integer", "minimum": 1},
                        },
                        "required": ["resource"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "use_herbs",
                    "description": "Consume one herb from your inventory to heal yourself.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "idle",
                    "description": "Do nothing this turn.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
        ]

        input_messages = [
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": prompt},
        ]

        return self._create_response(
            input_messages=input_messages,
            max_output_tokens=400,
            temperature=0.0,
            tools=tools,
        )

    def retry_speak(self, base_prompt: str, tools: list[dict]) -> Any:
        """Retry a speak request when previous response was invalid."""
        input_messages = [
            {"role": "system", "content": base_prompt},
            {
                "role": "user",
                "content": (
                    "Previous output was invalid - please return a valid `send_message` function call containing {'content': '<your message>'}."
                ),
            },
        ]

        tool_choice = {"type": "function", "function": {"name": "send_message"}}

        return self._create_response(
            input_messages=input_messages,
            max_output_tokens=200,
            temperature=0.0,
            tools=tools,
            tool_choice=tool_choice,
        )

    def retry_act(self, base_prompt: str, tools: list[dict]) -> Any:
        """Retry an act request when previous response was invalid."""
        input_messages = [
            {"role": "system", "content": base_prompt},
            {
                "role": "user",
                "content": (
                    "Previous output was invalid - please return a valid function call matching one of the provided action functions (gather, move, build, eat, drink, idle)."
                ),
            },
        ]

        return self._create_response(
            input_messages=input_messages,
            max_output_tokens=400,
            temperature=0.0,
            tools=tools,
        )
