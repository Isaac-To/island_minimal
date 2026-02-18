from openai import OpenAI
from region import Region, Beach, Forest, Cave, Plains
from messaging import Message


class Agent:
    def __init__(self, name: str):
        self.id = id(self)
        self.name = name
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

    def base_prompt(self, region: Region):
        system_prompt = f"""You are {self.name}, a survivor on a deserted island. You are currently in {region.name}. Your current stats are: {self.stats}. The resources available in this region are: {region.base_resource}. 

        This is your memory: {self.memory}

        These are actions that you can perform:
        {self.tools}

        Other agents in your vicinity: {region.chat_room.users}
        """
        return system_prompt
    
    def execute_action(self, action: str, region: Region):
        # Placeholder for action execution logic
        pass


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
        self.agents = [Agent("") for i in range(agent_count)]
        for agent in self.agents:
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

    def step(self):
        # Placeholder for world update logic (e.g., resource regeneration, agent actions)
        pass


if __name__ == "__main__":
    world = World(agent_count=5)
    print("Initial agent locations:")
    for agent in world.agents:
        region = world.get_agent_region(agent.id)
        print(f"Agent {agent.name} is in {region}")
    print("\nRegion descriptions:")
    for region in world.regions.values():
        print(region.natural_langauge_description())
