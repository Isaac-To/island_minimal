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

    def _apply_danger_events(self):
        """Check each region for random danger events and notify agents.

        The "danger" value for a region is divided by the number of agents
        currently present. If the resulting per-agent danger exceeds a fixed
        threshold a random event may occur. There are two possible outcomes:

        * **Accident** – unavoidable damage inflicted on everyone in the region.
          Damage is drawn from a gaussian distribution and clamped to the
          [0.1, 0.9] range, rounded to the nearest tenth.
        * **Beast encounter** – we roll a uniform value against the scaled
          danger.  If the roll "passes" (greater than half the per-agent
          danger) the agents are rewarded with one food each; otherwise each
          agent individually takes gaussian damage in the [0.1, 0.5] range.

        All events are broadcast via ``send_message`` so that every agent in
        the affected region receives a notification and therefore adds the
        occurrence to their memory.
        """
        THRESHOLD = 1.0
        for region_name, region in self.regions.items():
            users = region.chat_room.users
            if not users:
                continue
            per_agent = region.base_danger / len(users)
            if per_agent <= THRESHOLD:
                continue
            # choose accident vs beast at random
            if randomizer.random() < 0.5:
                # accident: each agent suffers its own random damage severity
                def describe(d):
                    if d >= 0.7:
                        return "critical"
                    if d >= 0.4:
                        return "a lot"
                    if d >= 0.2:
                        return "moderate"
                    return "light"

                # send a generic broadcast first so everyone knows an accident occurred
                self.send_message(
                    "system",
                    "An accident occurred injuring those present.",
                    region_name,
                )
                for agent in self.agents:
                    if agent.name in users:
                        dmg = randomizer.gauss(0.5, 0.2)
                        dmg = max(0.1, min(0.9, dmg))
                        dmg = round(dmg, 1)
                        agent.stats["health"] = max(
                            0.0, agent.stats.get("health", 0.0) - dmg
                        )
                        severity = describe(dmg)
                        agent.recieve_msg(
                            Message(
                                "system",
                                f"You suffered {severity} damage in an accident.",
                            )
                        )
            else:
                # beast encounter
                beast_roll = randomizer.uniform(0, per_agent)
                if beast_roll > per_agent / 2:
                    # success: everyone gets food
                    for agent in self.agents:
                        if agent.name in users:
                            agent.inventory["food"] = (
                                agent.inventory.get("food", 0) + 1
                            )
                    self.send_message(
                        "system",
                        "A beast was defeated; everyone gained food.",
                        region_name,
                    )
                else:
                    for agent in self.agents:
                        if agent.name in users:
                            dmg = randomizer.gauss(0.3, 0.1)
                            dmg = max(0.1, min(0.5, dmg))
                            dmg = round(dmg, 1)
                            agent.stats["health"] = max(
                                0.0, agent.stats.get("health", 0.0) - dmg
                            )
                    self.send_message(
                        "system",
                        "A beast attacked; everyone took damage.",
                        region_name,
                    )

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
        # first, update every agent's basic needs so their subsequent decisions
        # are aware of current hunger/thirst levels.  If an agent dies during
        # the update we remove them before communication starts and notify
        # nearby survivors via a message.
        to_remove = []
        for agent in list(self.agents):
            # determine the region and whether there's a shelter
            region_name = self.get_agent_region(agent.name)
            region = self.regions.get(region_name)
            # if the region has a shelter, neutralize temperature effects
            temp = agent.stats.get("temperature_delta", 0.0)
            if region and getattr(region, "has_shelter", False):
                temp = 0.0
            agent.update_needs(temperature_delta=temp)
            if agent.stats.get("health", 0) <= 0.0:
                # compute a human-readable reason for the death if possible
                reasons = []
                if agent.stats.get("hunger", 0) >= 1.0:
                    reasons.append("starvation")
                if agent.stats.get("thirst", 0) >= 1.0:
                    reasons.append("dehydration")
                if reasons:
                    reason_str = " and ".join(reasons)
                    death_msg = f"{agent.name} has died of {reason_str}."
                else:
                    death_msg = f"{agent.name} has died."

                # broadcast death to everyone currently in the same region
                self.send_message(agent.name, death_msg, region_name)
                to_remove.append((agent, region_name))
        for agent, region_name in to_remove:
            if agent in self.agents:
                self.agents.remove(agent)
            if agent.name in self.regions[region_name].chat_room.users:
                self.regions[region_name].chat_room.users.remove(agent.name)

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

            # eating/drinking adjusts hunger/thirst and inventory
            if action_msg.action_type == "eat":
                resource = action_msg.details.get("resource")
                amount = int(action_msg.details.get("amount", 1))
                inv_amount = agent.inventory.get(resource, 0)
                if inv_amount >= amount:
                    agent.inventory[resource] = inv_amount - amount
                    if agent.inventory[resource] <= 0:
                        agent.inventory.pop(resource, None)
                    # normal food reduces hunger
                    agent.stats["hunger"] = max(0.0, agent.stats["hunger"] - 0.5 * amount)
                    print(f"{agent.name} ate {amount} {resource}(s); hunger now {agent.stats['hunger']}")
                else:
                    print(f"{agent.name} tried to eat {amount} {resource}(s) but only had {inv_amount}")

            if action_msg.action_type == "use_herbs":
                inv_amount = agent.inventory.get("herbs", 0)
                if inv_amount >= 1:
                    agent.inventory["herbs"] = inv_amount - 1
                    if agent.inventory["herbs"] <= 0:
                        agent.inventory.pop("herbs", None)
                    heal = 0.2
                    agent.stats["health"] = min(1.0, agent.stats.get("health", 0.0) + heal)
                    print(f"{agent.name} used 1 herb; health now {agent.stats['health']}")
                    # record memory directly as well
                    agent.recieve_action(Action(agent.name, "use_herbs", {}))
                else:
                    print(f"{agent.name} tried to use an herb but had none")

            if action_msg.action_type == "drink":
                resource = action_msg.details.get("resource")
                amount = int(action_msg.details.get("amount", 1))
                inv_amount = agent.inventory.get(resource, 0)
                if inv_amount >= amount:
                    agent.inventory[resource] = inv_amount - amount
                    if agent.inventory[resource] <= 0:
                        agent.inventory.pop(resource, None)
                    agent.stats["thirst"] = max(0.0, agent.stats["thirst"] - 0.5 * amount)
                    print(f"{agent.name} drank {amount} {resource}(s); thirst now {agent.stats['thirst']}")
                else:
                    print(f"{agent.name} tried to drink {amount} {resource}(s) but only had {inv_amount}")

            # building structures (shelter/home)
            if action_msg.action_type == "build":
                struct = action_msg.details.get("structure_type", "").strip().lower()
                if struct in ("shelter", "home"):
                    if region.has_shelter:
                        print(f"{agent.name} attempted to build a shelter but one already exists.")
                    else:
                        stones = agent.inventory.get("stone", 0)
                        wood = agent.inventory.get("wood", 0)
                        if stones >= 3 and wood >= 5:
                            # consume resources
                            agent.inventory["stone"] = stones - 3
                            if agent.inventory["stone"] <= 0:
                                agent.inventory.pop("stone", None)
                            agent.inventory["wood"] = wood - 5
                            if agent.inventory["wood"] <= 0:
                                agent.inventory.pop("wood", None)
                            region.has_shelter = True
                            print(f"{agent.name} built a shelter in {region_name}")
                        else:
                            print(
                                f"{agent.name} attempted to build a shelter but lacked resources (stone: {stones}, wood: {wood})"
                            )
                elif struct in ("ship", "leave_island"):
                    # attempt to construct a regular ship and leave the island
                    stones = agent.inventory.get("stone", 0)
                    wood = agent.inventory.get("wood", 0)
                    water = agent.inventory.get("water", 0)
                    food = agent.inventory.get("food", 0)
                    if stones >= 4 and wood >= 20 and water >= 5 and food >= 5:
                        # consume materials
                        agent.inventory["stone"] = stones - 4
                        if agent.inventory["stone"] <= 0:
                            agent.inventory.pop("stone", None)
                        agent.inventory["wood"] = wood - 20
                        if agent.inventory["wood"] <= 0:
                            agent.inventory.pop("wood", None)
                        agent.inventory["water"] = water - 5
                        if agent.inventory["water"] <= 0:
                            agent.inventory.pop("water", None)
                        agent.inventory["food"] = food - 5
                        if agent.inventory["food"] <= 0:
                            agent.inventory.pop("food", None)
                        # remove the agent from world
                        if agent in self.agents:
                            self.agents.remove(agent)
                        if agent.name in region.chat_room.users:
                            region.chat_room.users.remove(agent.name)
                        print(f"{agent.name} built a ship and left the island.")
                    else:
                        print(
                            f"{agent.name} attempted to build a ship but lacked resources (stone: {stones}, wood: {wood}, water: {water}, food: {food})"
                        )
                elif struct in ("big ship", "bigger ship"):
                    # build a large vessel that takes everyone off the island
                    total_agents = len(self.agents)
                    stones = agent.inventory.get("stone", 0)
                    wood = agent.inventory.get("wood", 0)
                    water = agent.inventory.get("water", 0)
                    food = agent.inventory.get("food", 0)
                    required_water = 5 * total_agents
                    required_food = 5 * total_agents
                    if (
                        stones >= 8
                        and wood >= 35
                        and water >= required_water
                        and food >= required_food
                    ):
                        # consume only from builder's inventory
                        agent.inventory["stone"] = stones - 8
                        if agent.inventory["stone"] <= 0:
                            agent.inventory.pop("stone", None)
                        agent.inventory["wood"] = wood - 35
                        if agent.inventory["wood"] <= 0:
                            agent.inventory.pop("wood", None)
                        agent.inventory["water"] = water - required_water
                        if agent.inventory["water"] <= 0:
                            agent.inventory.pop("water", None)
                        agent.inventory["food"] = food - required_food
                        if agent.inventory["food"] <= 0:
                            agent.inventory.pop("food", None)
                        # remove everyone from the world and clear all chatrooms
                        for r in self.regions.values():
                            r.chat_room.users.clear()
                        self.agents.clear()
                        print(
                            f"{agent.name} built a big ship; all survivors leave."
                        )
                    else:
                        print(
                            f"{agent.name} attempted to build a big ship but lacked resources (stone: {stones}, wood: {wood}, water: {water}/{required_water}, food: {food}/{required_food})"
                        )
                else:
                    print(f"{agent.name} attempted to build unknown structure '{struct}'")
        # after all agents have acted, handle any danger-based random events
        self._apply_danger_events()
