from openai import OpenAI
from typing import Optional, Any

from config import parameters, randomizer
from ai_client import parse_func_args, extract_message_content, create_client
from region import Region
from messaging import Action, Message


# This module defines the Agent class. The logic for generating names,
# backstories, speaking, and acting was previously bundled in main.py; it is
# now contained here to keep responsibilities clear.


class Agent:
    def __init__(self, client: Optional[OpenAI] = None):
        # allow injection for testing; otherwise create a fresh client
        self.client = client or create_client()
        self.gender = randomizer.choice(["male", "female"])
        self.name = self._generate_name()
        self.stats = {
            "health": 1.0,
            "hunger": 0.0,
            "thirst": 0.0,
            "temperature_delta": 0.0,
        }
        self.memory = self._generate_backstory()
        self.inventory = {}

    def _generate_name(self) -> str:
        resp = self.client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Generate a unique name for an agent in a deserted island "
                        f"survival scenario. Do not include any additional text or "
                        f"formatting, just the name. For example: 'Darwin Parker' "
                        f"or 'Morgan Lee'. This agent is {self.gender}"
                    ),
                }
            ],
            functions=[
                {
                    "name": "generate_name",
                    "description": "Generate a unique name for an agent in a deserted island survival scenario.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "The unique name generated for the agent.",
                            }
                        },
                        "required": ["name"],
                    },
                }
            ],
            temperature=0.7,
            max_tokens=10,
        )
        return resp.choices[0].message.content.strip()  # type: ignore

    def _generate_backstory(self) -> str:
        resp = self.client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Generate a brief backstory from the 1st person perspective "
                        f"for a survivor named {self.name} stranded on a deserted "
                        f"island. Include their personality, skills. Keep it concise, "
                        f"around 2-3 sentences. Be diverse, creative, and avoid "
                        f"clich\u00e9s. They can be villainous, heroic, or anywhere in "
                        f"between. Do not include any additional text or formatting, "
                        f"just the backstory. You can include specific moments in "
                        f"their life that shaped them. Be sure to make the backstory "
                        f"unique and interesting."
                    ),
                }
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        return resp.choices[0].message.content.strip()  # type: ignore

    def state_summary(self) -> str:
        health_thresholds = {"healthy": 0.7, "injured": 0.4, "critical": 0.1}
        hunger_thresholds = {"satiated": 0.3, "hungry": 0.7, "starving": 0.9}
        thirst_thresholds = {"hydrated": 0.3, "thirsty": 0.7, "dehydrated": 0.9}
        temp_thresholds = {
            "comfortable": (-0.5, 0.5),
            "cold": (-float("inf"), -0.5),
            "hot": (0.5, float("inf")),
        }
        health_status = next(
            (s for s, t in health_thresholds.items() if self.stats["health"] >= t),
            "critical",
        )
        hunger_status = next(
            (s for s, t in hunger_thresholds.items() if self.stats["hunger"] <= t),
            "starving",
        )
        thirst_status = next(
            (s for s, t in thirst_thresholds.items() if self.stats["thirst"] <= t),
            "dehydrated",
        )
        temp_status = next(
            (s for s, (low, high) in temp_thresholds.items()
             if low <= self.stats["temperature_delta"] <= high),
            "uncomfortable",
        )
        return f"{health_status}, {hunger_status}, {thirst_status}, {temp_status}"

    def condense_memory(self):
        """Ensure memory stays within token limits by summarizing if needed.

        We approximate token count by assuming 1 token ~= 5 characters.  When the
        memory string grows beyond the ~16384 token limit we trim/summarize it.
        The exact summarization algorithm here is simple: replace the existing
        memory with a brief notice and retain only the most recent portion of
        the original text.  This keeps memory from ballooning and can be called
        after every update.
        """
        # constants for the approximation; defined here so tests can override if
        # necessary.
        MAX_TOKENS = 16384
        CHARS_PER_TOKEN = 5

        max_chars = MAX_TOKENS * CHARS_PER_TOKEN
        if len(self.memory) <= max_chars:
            return

        # memory is too large; ask the LLM to summarize it.  We give the model
        # the entire memory and request a concise summary.  If the call fails for
        # any reason we fall back to a simple truncation so that the agent still
        # remains operable.
        prompt = (
            "Your task is to summarize the following character memory log for a "
            "deserted island survival simulation.  Keep the summary brief but "
            "preserve any salient facts, personalities, or events.  Do not include "
            "any additional commentary.\n\n" + self.memory
        )
        try:
            resp = self.client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {"role": "system", "content": "You summarize memory logs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=1024,
            )
            summary = resp.choices[0].message.content.strip()  # type: ignore
            if summary:
                self.memory = summary
                return
        except Exception:
            # if anything goes wrong we fall back to a basic truncation below
            pass

        # fallback truncation behavior: keep the last half of the budget.
        retain_chars = max_chars // 2
        truncated = self.memory[-retain_chars:]
        self.memory = (
            "[Memory condensed due to size]\n" + truncated
        )

    def recieve_msg(self, msg: Message):
        self.memory += f"\nMessage from {msg.sender}: {msg.content}"
        # keep memory from growing unbounded
        self.condense_memory()

    def recieve_action(self, action_msg: Action):
        self.memory += (
            f"\nAction taken by {action_msg.name}: {action_msg.action_type} "
            f"with details {action_msg.details}"
        )
        self.condense_memory()

    def update_needs(self, temperature_delta: float | None = None):
        """Increment hunger/thirst each step and apply health penalties.

        By default hunger rises by 0.1 and thirst by 0.2 on every world step,
        but the actual rate depends on the agent's current temperature delta.
        Cold temperatures (temperature_delta < -0.5) double the hunger rate,
        while hot temperatures (temperature_delta > 0.5) double the thirst
        rate.  These thresholds mirror the categories used by ``state_summary``
        for consistency.  Values are clamped to 1.0 so they can be used by the
        state_summary thresholds.  If an agent becomes fully starving or
        dehydrated (>= 1.0) they lose health each step; this is intentionally
        simple and can be tuned later.

        If ``temperature_delta`` is provided it overrides the value stored in
        ``self.stats``.  ``World.step`` passes ``0.0`` when the agent is inside a
        shelter so that extreme temperatures no longer affect needs.
        """
        # determine rates; base values may be doubled depending on temperature
        temp = (
            temperature_delta
            if temperature_delta is not None
            else self.stats.get("temperature_delta", 0.0)
        )
        hunger_rate = 0.1 * (2 if temp < -0.5 else 1)
        thirst_rate = 0.2 * (2 if temp > 0.5 else 1)

        # increment with clamping
        self.stats["hunger"] = min(1.0, self.stats.get("hunger", 0.0) + hunger_rate)
        self.stats["thirst"] = min(1.0, self.stats.get("thirst", 0.0) + thirst_rate)

        # penalties for being at critical levels; do not clamp health here so
        # death logic elsewhere can detect when it falls below zero.  Formerly
        # we subtracted separate amounts for hunger and thirst; simplify so that
        # health drops by 0.1 once per step if either need is maxed.
        if self.stats["hunger"] >= 1.0 or self.stats["thirst"] >= 1.0:
            # penalty for starving or dehydrated; health may drop below zero and
            # death is handled elsewhere in the world logic.
            self.stats["health"] -= 0.1
        else:
            # recover health when neither need is critical.  Base rate is 0.1
            # per tick.  If the agent has any herbs available, the recovery rate
            # is replaced by a flat +0.3 instead of the base amount.
            if self.inventory.get("herbs", 0) > 0:
                heal_amount = 0.3
            else:
                heal_amount = 0.1
            # clamp back up to 1.0
            self.stats["health"] = min(1.0, self.stats.get("health", 0.0) + heal_amount)


    def base_prompt(self, region: Region) -> str:
        return (
            f"You are {self.name}, a {self.gender} survivor on a deserted "
            f"island. You are currently in {region.name}. You are currently "
            f"{self.state_summary()}. The resources available in this region "
            f"are: {region.natural_langauge_description()}.\n\n"
            f"This is your memory: {self.memory}\n\n"
            f"Other agents in your vicinity: {region.chat_room.users}"
            f"Your inventory: {', '.join(f'{k}: {v}' for k, v in self.inventory.items()) if self.inventory else 'empty'}"
        )

    def speak(self, region: Region) -> Any:
        base_prompt = self.base_prompt(region)
        functions = [
            {
                "name": "send_message",
                "description": "Send a message to all agents in your current region.",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string", "description": "The content of the message to send."}},
                    "required": ["content"],
                    "additionalProperties": False,
                },
            }
        ]
        prompt = (
            f"{base_prompt}\n\nDecide a single short message to send to other agents. "
            "You MUST respond by calling the `send_message` function (no plain text). "
            "Return an object matching the schema exactly."
        )
        response = self.client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {"role": "system", "content": base_prompt},
                {"role": "user", "content": prompt},
            ],
            functions=functions,  # type: ignore
            function_call={"name": "send_message"},
            temperature=0.0,
            max_tokens=200,
        )
        msg = response.choices[0].message
        args = parse_func_args(msg)
        content = args.get("content") if isinstance(args, dict) else None
        if not content or not isinstance(content, str) or not content.strip():
            retry = self.client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {"role": "system", "content": base_prompt},
                    {"role": "user", "content": (
                        "Previous output was invalid - please return a valid `send_message` function call containing {'content': '<your message>'}."
                    )},
                ],
                functions=functions,  # type: ignore
                function_call={"name": "send_message"},
                temperature=0.0,
                max_tokens=200,
            )
            return retry.choices[0].message
        return msg

    def act(self, region: Region) -> Action:
        base_prompt = self.base_prompt(region)
        functions = [
            {
                "name": "gather",
                "description": "Gather natural resources from the current region. The system will determine which resources to collect.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            {
                "name": "move",
                "description": "Move to another named region.",
                "parameters": {
                    "type": "object",
                    "properties": {"destination": {"type": "string", "description": "Region name to move to (beach, forest, cave, plains)"}},
                    "required": ["destination"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "build",
                "description": "Construct a structure such as a shelter or ship. Shelters cost 3 stone and 5 wood. A standard ship costs 4 stone, 20 wood, 5 water and 5 food and will cause you to leave the island; a bigger ship costs 8 stone, 35 wood and 5 water and 5 food per agent, allowing everyone to leave the island.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_type": {"type": "string", "description": "Type of structure (e.g. 'shelter', 'ship')"},
                        "amount": {"type": "integer", "minimum": 1, "description": "Optional scale/quantity"},
                    },
                    "required": ["structure_type"],
                    "additionalProperties": False,
                },
            },

            {
                "name": "eat",
                "description": "Consume a food resource.",
                "parameters": {
                    "type": "object",
                    "properties": {"resource": {"type": "string"}, "amount": {"type": "integer", "minimum": 1}},
                    "required": ["resource"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "drink",
                "description": "Drink a liquid resource.",
                "parameters": {
                    "type": "object",
                    "properties": {"resource": {"type": "string"}, "amount": {"type": "integer", "minimum": 1}},
                    "required": ["resource"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "use_herbs",
                "description": "Consume one herb from your inventory to heal yourself.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            {"name": "idle", "description": "Do nothing this turn.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
        ]
        prompt = (
            f"{base_prompt}\n\n"
            "You can perform one of several actions this turn. "
            "If you choose to use the `build` action you must specify a structure_type. "
            "A shelter costs 3 stone and 5 wood and will protect you from temperature extremes and danger. "
            "A ship (also known as 'leave_island') costs 4 stone, 20 wood, 5 water and 5 food; if you successfully build a ship you will leave the island. "
            "A bigger ship requires 8 stone, 35 wood, and 5 water and 5 food per agent on the island; building it causes everyone to depart. "
            "You can also `eat` or `drink` resources to reduce hunger/thirst, and you may `use_herbs` (specify an amount) to heal yourself if you have herbs in your inventory. "
            "Decide a single action for the agent. "
            "You MUST respond by calling exactly one of the provided action functions (gather, move, build, eat, drink, use_herbs, idle) - no plain text. "
            "Return a JSON object matching the called function's schema exactly."
        )
        response = self.client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {"role": "system", "content": base_prompt},
                {"role": "user", "content": prompt},
            ],
            functions=functions,  # type: ignore
            temperature=0.0,
            max_tokens=400,
        )
        msg = response.choices[0].message
        func_call = getattr(msg, "function_call", None)
        func_name = getattr(func_call, "name", None) if func_call else None
        args = parse_func_args(msg) if func_call else {}
        allowed = {"gather", "move", "build", "eat", "drink", "idle"}
        if not func_name or func_name not in allowed:
            retry = self.client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {"role": "system", "content": base_prompt},
                    {"role": "user", "content": (
                        "Previous output was invalid - please return a valid function call matching one of the provided action functions (gather, move, build, eat, drink, idle)."
                    )},
                ],
                functions=functions,  # type: ignore
                temperature=0.0,
                max_tokens=400,
            )
            msg = retry.choices[0].message
            func_call = getattr(msg, "function_call", None)
            func_name = getattr(func_call, "name", None) if func_call else None
            args = parse_func_args(msg) if func_call else {}
        if func_name in allowed:
            details = {k: v for k, v in (args or {}).items() if v is not None}
            return Action(self.name, func_name, details)
        # fallbacks
        content = extract_message_content(msg)
        try:
            parsed = json.loads(content)
            action_name = (
                parsed.get("action") or parsed.get("name") or parsed.get("action_type")
            )
            details = (
                {k: v for k, v in parsed.items() if k not in ("action", "name", "action_type")}
                if isinstance(parsed, dict)
                else {}
            )
            if action_name:
                return Action(self.name, action_name, details)
        except Exception:
            pass
        if content.strip():
            parts = content.strip().split()
            action_name = parts[0].lower()
            details = {"raw": " ".join(parts[1:])} if len(parts) > 1 else {}
            return Action(self.name, action_name, details)
        return Action(self.name, "idle", {})
