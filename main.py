class Message:
    def __init__(self, sender: str, content: str):
        self.sender = sender
        self.content = content


class ChatRoom:
    def __init__(self, name: str):
        self.name = name
        self.users = []  # List of agent ids in the chat room
        self.inbox = []

    def send_message(self, msg: Message):
        self.inbox.append(msg)


class Region:
    def __init__(self):
        # Base region properties
        self.name = "Unknown"
        self.base_danger = 0
        self.base_resource = {"water": 0, "food": 0, "stone": 0, "wood": 0, "herbs": 0}
        self.chat_room = ChatRoom(self.name)
        self.modifiers = {}


class Beach(Region):
    def __init__(self):
        super().__init__()
        self.name = "Beach"
        self.base_resource["water"] = 0
        self.base_resource["food"] = 5
        self.base_resource["stone"] = 5
        self.base_resource["wood"] = 5
        self.base_resource["herbs"] = 0


class Forest(Region):
    def __init__(self):
        super().__init__()
        self.name = "Forest"
        self.base_danger = 10
        self.base_resource["water"] = 0
        self.base_resource["food"] = 20
        self.base_resource["stone"] = 10
        self.base_resource["wood"] = 30
        self.base_resource["herbs"] = 30


class Cave(Region):
    def __init__(self):
        super().__init__()
        self.name = "Cave"
        self.base_danger = 20
        self.base_resource["water"] = 10
        self.base_resource["food"] = 0
        self.base_resource["stone"] = 30
        self.base_resource["wood"] = 0
        self.base_resource["herbs"] = 20


class Plains(Region):
    def __init__(self):
        super().__init__()
        self.name = "Plains"
        self.base_danger = 5
        self.base_resource["water"] = 10
        self.base_resource["food"] = 30
        self.base_resource["stone"] = 0
        self.base_resource["wood"] = 0
        self.base_resource["herbs"] = 0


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


class World:
    def __init__(self, agent_count: int):
        self.regions = {
            "beach": Beach(),
            "forest": Forest(),
            "cave": Cave(),
            "plains": Plains(),
        }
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

