from openai import OpenAI
import os
import dotenv
import random
import json

from region import Region, Beach, Forest, Cave, Plains
from messaging import Action, Message

dotenv.load_dotenv()  # Load environment variables from .env file

parameters = {
    "MODEL": "gpt-4.1",
    "AI_ENDPOINT": "https://api.openai.com/v1",
    "AI_API_KEY": "",
}

randomizer = random.Random()

# Load environment variables into parameters
for key in parameters:
    env_value = os.getenv(key.upper())
    if env_value is not None:
        parameters[key] = env_value

print("Loaded parameters:", parameters)

client = OpenAI(
    api_key=parameters["AI_API_KEY"],
    base_url=parameters["AI_ENDPOINT"],
)


class Agent:
    def __init__(self, client: OpenAI = client):
        self.gender = randomizer.choice(
            ["male", "female"]
        )  # Could be used for more personalized prompts
        self.name = (
            client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {
                        "role": "system",
                        "content": f"Generate a unique name for an agent in a deserted island survival scenario. Do not include any additional text or formatting, just the name. For example: 'Darwin Parker' or 'Morgan Lee'. This agent is {self.gender}",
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
            .choices[0]
            .message.content.strip()  # type: ignore
        )
        self.stats = {
            "health": 1.0,
            "hunger": 0.0,
            "thirst": 0.0,
            "temperature_delta": 0.0,  # Offset from ideal temperature
        }
        # Start off with a backstory in memory
        self.memory = (
            client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {
                        "role": "system",
                        "content": f"Generate a brief backstory from the 1st person perspective for a survivor named {self.name} stranded on a deserted island. Include their personality, skills. Keep it concise, around 2-3 sentences. Be diverse, creative, and avoid clichés. They can be villainous, heroic, or anywhere in between. Do not include any additional text or formatting, just the backstory. You can include specific moments in their life that shaped them. Be sure to make the backstory unique and interesting.",
                    }
                ],
                temperature=0.7,
                max_tokens=1024,
            )
            .choices[0]
            .message.content.strip()
        )  # type: ignore
        self.inventory = {}

    def state_summary(self):
        health_thresholds = {
            "healthy": 0.7,
            "injured": 0.4,
            "critical": 0.1,
        }
        hunger_thresholds = {
            "satiated": 0.3,
            "hungry": 0.7,
            "starving": 0.9,
        }
        thirst_thresholds = {
            "hydrated": 0.3,
            "thirsty": 0.7,
            "dehydrated": 0.9,
        }
        temp_thresholds = {
            "comfortable": (-0.5, 0.5),
            "cold": (-float("inf"), -0.5),
            "hot": (0.5, float("inf")),
        }
        health_status = next(
            (
                status
                for status, threshold in health_thresholds.items()
                if self.stats["health"] >= threshold
            ),
            "critical",
        )
        hunger_status = next(
            (
                status
                for status, threshold in hunger_thresholds.items()
                if self.stats["hunger"] <= threshold
            ),
            "starving",
        )
        thirst_status = next(
            (
                status
                for status, threshold in thirst_thresholds.items()
                if self.stats["thirst"] <= threshold
            ),
            "dehydrated",
        )
        temp_status = next(
            (
                status
                for status, (low, high) in temp_thresholds.items()
                if low <= self.stats["temperature_delta"] <= high
            ),
            "uncomfortable",
        )
        return f"{health_status}, {hunger_status}, {thirst_status}, {temp_status}"

    def condense_memory(self):
        # TODO: Summarize memory piecewise when it exceeds a certain length
        pass

    def recieve_msg(self, msg: Message):
        self.memory += f"\nMessage from {msg.sender}: {msg.content}"

    def recieve_action(self, action_msg: Action):
        self.memory += f"\nAction taken by {action_msg.name}: {action_msg.action_type} with details {action_msg.details}"

    def base_prompt(self, region: Region):
        system_prompt = f"""You are {self.name}, a {self.gender} survivor on a deserted island. You are currently in {region.name}. You are currently {self.state_summary()}. The resources available in this region are: {region.natural_langauge_description()}. 

        This is your memory: {self.memory}

        Other agents in your vicinity: {region.chat_room.users}
        """
        return system_prompt

    def speak(self, region: Region, client: OpenAI):
        base_prompt = self.base_prompt(region)
        # Standardized send_message schema — model MUST call this
        functions = [
            {
                "name": "send_message",
                "description": "Send a message to all agents in your current region.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "The content of the message to send.",
                        }
                    },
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

        communication = client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {"role": "system", "content": base_prompt},
                {"role": "user", "content": prompt},
            ],
            functions=functions,  # type: ignore
            function_call={"name": "send_message"},  # force function call
            temperature=0.0,  # deterministic
            max_tokens=200,
        )

        msg = communication.choices[0].message

        def _parse_func_args(message):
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

        args = _parse_func_args(msg)
        content = args.get("content") if isinstance(args, dict) else None

        # Basic validation — retry once if empty/malformed
        if not content or not isinstance(content, str) or not content.strip():
            retry = client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {"role": "system", "content": base_prompt},
                    {
                        "role": "user",
                        "content": "Previous output was invalid — please return a valid `send_message` function call containing {'content': '<your message>'}.",
                    },
                ],
                functions=functions,  # type: ignore
                function_call={"name": "send_message"},
                temperature=0.0,
                max_tokens=200,
            )
            return retry.choices[0].message

        return msg

    def act(self, region: Region, client: OpenAI):
        base_prompt = self.base_prompt(region)
        # Split single `perform_action` into separate action tools (one function per action)
        functions = [
            {
                "name": "gather",
                "description": "Gather a natural resource from the current region.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "resource": {"type": "string", "description": "Resource to gather (e.g. 'fish', 'wood')"},
                        "amount": {"type": "integer", "minimum": 1, "description": "Number of units to gather"},
                    },
                    "required": ["resource"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "move",
                "description": "Move to another named region.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string", "description": "Region name to move to (beach, forest, cave, plains)"},
                    },
                    "required": ["destination"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "build",
                "description": "Construct a structure or item.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_type": {"type": "string", "description": "Type of structure (e.g. 'shelter', 'fire')"},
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
                    "properties": {
                        "resource": {"type": "string"},
                        "amount": {"type": "integer", "minimum": 1},
                    },
                    "required": ["resource"],
                    "additionalProperties": False,
                },
            },
            {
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
            {
                "name": "idle",
                "description": "Do nothing this turn.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        ]

        prompt = (
            f"{base_prompt}\n\nDecide a single action for the agent. "
            "You MUST respond by calling exactly one of the provided action functions (gather, move, build, eat, drink, idle) — no plain text. "
            "Return a JSON object matching the called function's schema exactly."
        )

        # Let the model choose which action-function to call (function_call omitted → auto)
        response = client.chat.completions.create(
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

        # parse function_call arguments robustly
        def _parse_func_args(message):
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

        func_call = getattr(msg, "function_call", None)
        func_name = getattr(func_call, "name", None) if func_call else None
        args = _parse_func_args(msg) if func_call else {}

        allowed = {"gather", "move", "build", "eat", "drink", "idle"}

        # Retry once if the model didn't call a valid function
        if not func_name or func_name not in allowed:
            retry = client.chat.completions.create(
                model=parameters["MODEL"],
                messages=[
                    {"role": "system", "content": base_prompt},
                    {
                        "role": "user",
                        "content": "Previous output was invalid — please return a valid function call matching one of the provided action functions (gather, move, build, eat, drink, idle).",
                    },
                ],
                functions=functions,  # type: ignore
                temperature=0.0,
                max_tokens=400,
            )
            msg = retry.choices[0].message
            func_call = getattr(msg, "function_call", None)
            func_name = getattr(func_call, "name", None) if func_call else None
            args = _parse_func_args(msg) if func_call else {}

        if func_name in allowed:
            # Normalize details: only include provided keys
            details = {k: v for k, v in (args or {}).items() if v is not None}
            return Action(self.name, func_name, details)

        # Fallbacks: parse JSON/plain text as before
        content = msg.content or ""
        try:
            parsed = json.loads(content)
            action_name = (
                parsed.get("action") or parsed.get("name") or parsed.get("action_type")
            )
            details = (
                {
                    k: v
                    for k, v in parsed.items()
                    if k not in ("action", "name", "action_type")
                }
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


class World:
    def __init__(self, agent_count: int):
        self.regions = {
            "beach": Beach(),
            "forest": Forest(),
            "cave": Cave(),
            "plains": Plains(),
        }
        for region in self.regions.values():
            region.apply_modifiers()  # Ensure true_resource is initialized correctly
        self.agents = [Agent(client=client) for _ in range(agent_count)]
        for agent in self.agents:
            # All agents start on the beach
            self.regions["beach"].chat_room.users.append(agent.name)

    def move_agent(self, agent_name: str, from_region: str, to_region: str):
        if agent_name in self.regions[from_region].chat_room.users:
            self.regions[from_region].chat_room.users.remove(agent_name)
            self.regions[to_region].chat_room.users.append(agent_name)

    def get_agent_region(self, agent_name: str) -> str:
        for region_name, region in self.regions.items():
            if agent_name in region.chat_room.users:
                return region_name
        return "Unknown"

    def send_message(self, sender: str, content: str, region_name: str):
        msg = Message(sender, content)
        for agent in self.agents:
            if agent.name in self.regions[region_name].chat_room.users:
                agent.recieve_msg(msg)

    def send_action(self, agent: Agent, action_msg: Action, region: Region):
        for other_agent in self.agents:
            if other_agent.name in region.chat_room.users and (
                randomizer.random() < 0.5
                or action_msg.name == agent.name
                or action_msg.details.get("target_agent_name") == other_agent.name
            ):  # 50% chance other agents are aware of the action unless the action is performed by themselves or are targeting them
                other_agent.recieve_action(action_msg)

    def step(self):
        # Communication phase
        for i in range(3): # Each agent gets 3 chances to speak each turn to allow for back-and-forth communication
            shuffled_agents = self.agents[:]
            randomizer.shuffle(shuffled_agents)  # Randomize speaking order each step
            for agent in shuffled_agents:
                region_name = self.get_agent_region(agent.name)
                region = self.regions[region_name]
                comm_msg = agent.speak(region, client)  # Generate message

                # Extract message text whether model returned a function_call or plain content
                if getattr(comm_msg, "function_call", None):
                    raw_args = getattr(comm_msg.function_call, "arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            comm_args = json.loads(raw_args) if raw_args else {}
                        except Exception:
                            comm_args = {}
                    elif isinstance(raw_args, dict):
                        comm_args = raw_args
                    else:
                        comm_args = {}
                    content = comm_args.get("content", "")
                else:
                    content = comm_msg.content or ""

                print(f"{agent.name} in {region_name}: {content}")
                self.send_message(agent.name, content or "", region_name)  # ensure str
                # Print memory for debugging
                print(f"{agent.name}'s memory: {agent.memory}")

        shuffled_agents = self.agents[:]
        randomizer.shuffle(shuffled_agents)  # Randomize action order each step
        for agent in shuffled_agents:
            region_name = self.get_agent_region(agent.name)
            region = self.regions[region_name]
            action_msg = agent.act(region, client)  # Generate action (returns Action)
            print(
                f"{agent.name} in {region_name} takes action: {action_msg.action_type} with details {action_msg.details}"
            )
            self.send_action(agent, action_msg, region)  # type: ignore

            # Handle move actions: update the agent's location if destination is valid
            if action_msg.action_type == "move":
                dest_raw = action_msg.details.get("destination", "")
                if isinstance(dest_raw, str):
                    dest = dest_raw.strip().lower()
                else:
                    dest = str(dest_raw).strip().lower()

                if dest and dest in self.regions:
                    if dest != region_name:
                        # perform the move in world state
                        self.move_agent(agent.name, region_name, dest)
                        print(f"{agent.name} moved from {region_name} to {dest}")
                    else:
                        # moving to same region, ignore
                        print(f"{agent.name} attempted to move to their current region ({dest}); no change.")
                else:
                    print(f"{agent.name} attempted to move to unknown region '{dest_raw}'; ignoring.")


if __name__ == "__main__":
    world = World(agent_count=5)
    for step in range(3):
        print(f"\n--- Step {step+1} ---")
        world.step()
