from openai import OpenAI
import os
import dotenv
import random

from region import Region, Beach, Forest, Cave, Plains
from messaging import Message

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
    def __init__(self, name: str):
        self.id = id(self)
        self.name = name
        self.gender = randomizer.choice(["male", "female"])  # Could be used for more personalized prompts
        self.stats = {
            "health": 1.0,
            "hunger": 0.0,
            "thirst": 0.0,
            "temperature_delta": 0.0,  # Offset from ideal temperature
        }
        self.memory = ""  # Storage representation of the agent's memory
        self.tools = {
            "gather": "Gather resources from the environment.",
            "move": "Move to a different region.",
            "eat": "Consume food to reduce hunger.",
            "drink": "Consume water to reduce thirst.",
            "build": "Use resources to build shelter or tools.",
        }

    def condense_memory(self):
        # TODO: Summarize memory piecewise when it exceeds a certain length
        pass

    def recieve_msg(self, msg: Message):
        self.memory += f"\nMessage from {msg.sender}: {msg.content}"

    def base_prompt(self, region: Region):
        system_prompt = f"""You are {self.name}, a {self.gender} survivor on a deserted island. You are currently in {region.name}. Your current stats are: {self.stats}. The resources available in this region are: {region.base_resource}. 

        This is your memory: {self.memory}

        These are actions that you can take in your action phase:
        {self.tools}

        Other agents in your vicinity: {region.chat_room.users}
        """
        return system_prompt

    def speak(self, region: Region, client: OpenAI):
        base_prompt = self.base_prompt(region)
        # Define function schema for sending a message to the chat room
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
                },
            }
        ]
        prompt = f"{base_prompt}\n\nWhat message would you like to send to the other agents in your region? Respond with a JSON object containing the 'content' field for the message."
        communication = client.chat.completions.create(
            model=parameters["MODEL"],
            messages=[
                {"role": "system", "content": base_prompt},
                {"role": "user", "content": prompt},
            ],
            functions=functions,  # use 'functions' param for function-calling # type: ignore
            temperature=0.7,
            max_tokens=1024,
        )
        return communication.choices[0].message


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
        agent_names = []
        fail_count = 0
        self.agents = [Agent(name="") for _ in range(agent_count)]
        while len(agent_names) < agent_count:
            try:
                name = (
                    client.chat.completions.create(
                        model=parameters["MODEL"],
                        messages=[
                            {
                                "role": "system",
                                "content": f"Generate a unique name for an agent in a deserted island survival scenario. Do not include any additional text or formatting, just the name. For example: 'Darwin Parker' or 'Morgan Lee'. This agent is {self.agents[len(agent_names)].gender}",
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

                if name in agent_names:
                    continue  # Regenerate if name is not unique
                agent_names.append(name)
            except Exception as e:
                print(f"Error generating name: {e}")
                fail_count += 1
                if fail_count > 5:
                    print(
                        "Failed to generate unique names after multiple attempts. Using fallback names."
                    )
                    name = f"Agent_{len(agent_names) + 1}"
        for agent in self.agents:
            # Assign generated names to agents
            agent.name = agent_names[self.agents.index(agent)]
            # All agents start on the beach
            self.regions["beach"].chat_room.users.append(agent.id)

    def move_agent(self, agent_id: int, from_region: str, to_region: str):
        if agent_id in self.regions[from_region].chat_room.users:
            self.regions[from_region].chat_room.users.remove(agent_id)
            self.regions[to_region].chat_room.users.append(agent_id)

    def get_agent_region(self, agent_id: int) -> str:
        for region_name, region in self.regions.items():
            if agent_id in region.chat_room.users:
                return region_name
        return "Unknown"

    def send_message(self, sender: str, content: str, region_name: str):
        msg = Message(sender, content)
        for agent in self.agents:
            if agent.id in self.regions[region_name].chat_room.users:
                agent.recieve_msg(msg)

    def step(self):
        # Communication phase
        for agent in self.agents:
            region_name = self.get_agent_region(agent.id)
            region = self.regions[region_name]
            comm_msg = agent.speak(region, client)  # Generate message
            print(f"{agent.name} in {region_name}: {comm_msg.content}")
            self.send_message(
                agent.name, comm_msg.content, region_name # type: ignore
            )  #  type: ignore Forward message to other agents in the same region
            # Print memory for debugging
            print(f"{agent.name}'s memory: {agent.memory}")


if __name__ == "__main__":
    world = World(agent_count=5)
    world.step()
