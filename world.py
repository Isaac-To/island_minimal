from typing import Optional

from config import randomizer
from region import Beach, Forest, Cave, Plains, Region
from messaging import Action, Message
from agent import Agent
from ai_client import extract_message_content


class World:
    def __init__(self, agent_count: int, client: Optional[object] = None):
        # Each world can optionally share a single OpenAI client instance; tests can
        # pass a stub instead.
        self.regions = {
            "beach": Beach(),
            "forest": Forest(),
            "cave": Cave(),
            "plains": Plains(),
        }
        # initialize resources
        for region in self.regions.values():
            region.apply_modifiers()
        # create agents
        self.agents = [Agent(client=client) for _ in range(agent_count)]
        for agent in self.agents:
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

    def gather_resources(self, agent: Agent, region: Region) -> dict:
        """Perform gather logic for the given agent in the provided region.

        For each resource in the region, roll a 1-100 dice. If the roll exceeds
        `100 - resource_level` then the agent successfully collects one unit of
        that resource. The agent's inventory is incremented and the region's
        available amount is decremented. Returns a dict of gathered amounts.
        """
        gathered = {}
        # iterate over a copy since we may modify the region levels
        for resource, level in list(region.true_resource.items()):
            try:
                lvl = int(level)
            except Exception:
                lvl = 0
            # clamp to [0,100]
            lvl = max(0, min(100, lvl))
            if lvl == 0:
                continue
            roll = randomizer.randint(1, 100)
            if roll > 100 - lvl:
                # success: add to agent inventory
                agent.inventory[resource] = agent.inventory.get(resource, 0) + 1
                gathered[resource] = gathered.get(resource, 0) + 1
                # subtract from region
                region.true_resource[resource] = max(0, region.true_resource.get(resource, 0) - 1)
        return gathered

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
            ):
                other_agent.recieve_action(action_msg)

    def step(self):
        # Communication phase
        for _ in range(3):
            shuffled_agents = self.agents[:]
            randomizer.shuffle(shuffled_agents)
            for agent in shuffled_agents:
                region_name = self.get_agent_region(agent.name)
                region = self.regions[region_name]
                comm_msg = agent.speak(region)
                content = extract_message_content(comm_msg)
                print(f"{agent.name} in {region_name}: {content}")
                self.send_message(agent.name, content or "", region_name)
                print(f"{agent.name}'s memory: {agent.memory}")
                print(f"{agent.name}'s inventory: {agent.inventory}")

        shuffled_agents = self.agents[:]
        randomizer.shuffle(shuffled_agents)
        for agent in shuffled_agents:
            region_name = self.get_agent_region(agent.name)
            region = self.regions[region_name]
            action_msg = agent.act(region)
            print(
                f"{agent.name} in {region_name} takes action: {action_msg.action_type} with details {action_msg.details}"
            )
            self.send_action(agent, action_msg, region)

            # new gather handling: perform probabilistic resource roll for each
            # resource in the region and update the agent's inventory.
            if action_msg.action_type == "gather":
                gathered = self.gather_resources(agent, region)
                if gathered:
                    print(f"{agent.name} gathered: {gathered}")

            if action_msg.action_type == "move":
                dest_raw = action_msg.details.get("destination", "")
                if isinstance(dest_raw, str):
                    dest = dest_raw.strip().lower()
                else:
                    dest = str(dest_raw).strip().lower()
                if dest and dest in self.regions:
                    if dest != region_name:
                        self.move_agent(agent.name, region_name, dest)
                        print(f"{agent.name} moved from {region_name} to {dest}")
                    else:
                        print(
                            f"{agent.name} attempted to move to their current region ({dest}); no change."
                        )
                else:
                    print(f"{agent.name} attempted to move to unknown region '{dest_raw}'; ignoring.")
