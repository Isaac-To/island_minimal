from typing import Optional

from config import randomizer
import logging
from region import Beach, Forest, Cave, Plains, Region
from messaging import Action, Message
from agent import Agent
from ai_client import extract_message_content

logger = logging.getLogger(__name__)

ATTACK_DAMAGE_MIN = 0.1
ATTACK_DAMAGE_MAX = 0.5
ATTACK_WITNESS_PROBABILITY = 0.75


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
                region.true_resource[resource] = max(
                    0, region.true_resource.get(resource, 0) - 1
                )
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
                # affect only agents that are actually present in this region
                present_agents = [a for a in self.agents if a.name in users]
                for agent in present_agents:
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
                present_agents = [a for a in self.agents if a.name in users]
                if beast_roll > per_agent / 2:
                    # success: everyone present gets food
                    for agent in present_agents:
                        agent.inventory["food"] = agent.inventory.get("food", 0) + 1
                    self.send_message(
                        "system",
                        "A beast was defeated; everyone gained food.",
                        region_name,
                    )
                else:
                    for agent in present_agents:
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
            if other_agent.name in region.chat_room.users:
                if action_msg.action_type == "attack":
                    target_name = action_msg.details.get("target_agent_name")
                    if (
                        action_msg.name == agent.name
                        or target_name == other_agent.name
                        or randomizer.random() < ATTACK_WITNESS_PROBABILITY
                    ):
                        other_agent.recieve_action(action_msg)
                elif (
                    randomizer.random() < 0.5
                    or action_msg.name == agent.name
                    or action_msg.details.get("target_agent_name") == other_agent.name
                ):
                    other_agent.recieve_action(action_msg)
                elif (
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
                logger.info(f"%s in %s: %s", agent.name, region_name, content)
                self.send_message(agent.name, content or "", region_name)
                # logger.info("%s's memory: %s", agent.name, agent.memory)
                logger.info("%s's inventory: %s", agent.name, agent.inventory)

        shuffled_agents = self.agents[:]
        randomizer.shuffle(shuffled_agents)
        for agent in shuffled_agents:
            region_name = self.get_agent_region(agent.name)
            region = self.regions[region_name]
            action_msg = agent.act(region)
            logger.info(
                "%s in %s takes action: %s with details %s",
                agent.name,
                region_name,
                action_msg.action_type,
                action_msg.details,
            )
            self.send_action(agent, action_msg, region)

            # new gather handling: perform probabilistic resource roll for each
            # resource in the region and update the agent's inventory.
            if action_msg.action_type == "gather":
                gathered = self.gather_resources(agent, region)
                if gathered:
                    logger.info("%s gathered: %s", agent.name, gathered)

            if action_msg.action_type == "move":
                dest_raw = action_msg.details.get("destination", "")
                if isinstance(dest_raw, str):
                    dest = dest_raw.strip().lower()
                else:
                    dest = str(dest_raw).strip().lower()
                if dest and dest in self.regions:
                    if dest != region_name:
                        self.move_agent(agent.name, region_name, dest)
                        logger.info(
                            "%s moved from %s to %s", agent.name, region_name, dest
                        )
                    else:
                        logger.info(
                            "%s attempted to move to their current region (%s); no change.",
                            agent.name,
                            dest,
                        )
                else:
                    logger.warning(
                        "%s attempted to move to unknown region '%s'; ignoring.",
                        agent.name,
                        dest_raw,
                    )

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
                    agent.stats["hunger"] = max(
                        0.0, agent.stats["hunger"] - 0.5 * amount
                    )
                    logger.info(
                        "%s ate %s %s(s); hunger now %s",
                        agent.name,
                        amount,
                        resource,
                        agent.stats["hunger"],
                    )
                else:
                    logger.warning(
                        "%s tried to eat %s %s(s) but only had %s",
                        agent.name,
                        amount,
                        resource,
                        inv_amount,
                    )

            if action_msg.action_type == "use_herbs":
                inv_amount = agent.inventory.get("herbs", 0)
                if inv_amount >= 1:
                    agent.inventory["herbs"] = inv_amount - 1
                    if agent.inventory["herbs"] <= 0:
                        agent.inventory.pop("herbs", None)
                    heal = 0.2
                    agent.stats["health"] = min(
                        1.0, agent.stats.get("health", 0.0) + heal
                    )
                    logger.info(
                        "%s used 1 herb; health now %s",
                        agent.name,
                        agent.stats["health"],
                    )
                    # record memory directly as well
                    agent.recieve_action(Action(agent.name, "use_herbs", {}))
                else:
                    logger.warning("%s tried to use an herb but had none", agent.name)

            if action_msg.action_type == "drink":
                resource = action_msg.details.get("resource")
                amount = int(action_msg.details.get("amount", 1))
                inv_amount = agent.inventory.get(resource, 0)
                if inv_amount >= amount:
                    agent.inventory[resource] = inv_amount - amount
                    if agent.inventory[resource] <= 0:
                        agent.inventory.pop(resource, None)
                    agent.stats["thirst"] = max(
                        0.0, agent.stats["thirst"] - 0.5 * amount
                    )
                    logger.info(
                        "%s drank %s %s(s); thirst now %s",
                        agent.name,
                        amount,
                        resource,
                        agent.stats["thirst"],
                    )
                else:
                    logger.warning(
                        "%s tried to drink %s %s(s) but only had %s",
                        agent.name,
                        amount,
                        resource,
                        inv_amount,
                    )

            if action_msg.action_type == "give":
                target_name = action_msg.details.get("target_agent_name")
                resource = action_msg.details.get("resource")
                amount = int(action_msg.details.get("amount", 1))

                # Find target agent
                target_agent = None
                for other_agent in self.agents:
                    if other_agent.name == target_name:
                        target_agent = other_agent
                        break

                # Check if giver has enough of the resource
                inv_amount = agent.inventory.get(resource, 0)

                # Validate: target exists, same region, has enough inventory, valid amount
                if not target_agent:
                    logger.warning(
                        "%s tried to give to unknown agent '%s'",
                        agent.name,
                        target_name,
                    )
                elif target_name not in region.chat_room.users:
                    logger.warning(
                        "%s tried to give to %s but they are not in the same region",
                        agent.name,
                        target_name,
                    )
                elif amount <= 0:
                    logger.warning(
                        "%s tried to give invalid amount %d of %s",
                        agent.name,
                        amount,
                        resource,
                    )
                elif inv_amount < amount:
                    logger.warning(
                        "%s tried to give %d %s but only had %d",
                        agent.name,
                        amount,
                        resource,
                        inv_amount,
                    )
                else:
                    # Transfer successful
                    agent.inventory[resource] = inv_amount - amount
                    if agent.inventory[resource] <= 0:
                        agent.inventory.pop(resource, None)
                    target_agent.inventory[resource] = (
                        target_agent.inventory.get(resource, 0) + amount
                    )
                    logger.info(
                        "%s gave %d %s to %s", agent.name, amount, resource, target_name
                    )

            if action_msg.action_type == "attack":
                target_name = action_msg.details.get("target_agent_name")
                target_agent = None

                for other_agent in self.agents:
                    if other_agent.name == target_name:
                        target_agent = other_agent
                        break

                if not target_agent:
                    logger.warning(
                        "%s tried to attack unknown agent '%s'",
                        agent.name,
                        target_name,
                    )
                elif target_name not in region.chat_room.users:
                    logger.warning(
                        "%s tried to attack %s but they are not in the same region",
                        agent.name,
                        target_name,
                    )
                elif target_name == agent.name:
                    logger.warning("%s tried to attack themselves", agent.name)
                else:
                    damage = randomizer.uniform(ATTACK_DAMAGE_MIN, ATTACK_DAMAGE_MAX)
                    damage = round(damage, 1)
                    target_agent.stats["health"] = max(
                        0.0, target_agent.stats.get("health", 0.0) - damage
                    )
                    logger.info(
                        "%s attacked %s dealing %.1f damage",
                        agent.name,
                        target_name,
                        damage,
                    )

                    if target_agent.stats.get("health", 0) <= 0.0:
                        logger.info("%s died from %s's attack", target_name, agent.name)
                        for resource, amount in target_agent.inventory.items():
                            agent.inventory[resource] = (
                                agent.inventory.get(resource, 0) + amount
                            )
                        logger.info(
                            "%s looted %s from %s",
                            agent.name,
                            target_agent.inventory,
                            target_name,
                        )
                        target_agent.inventory.clear()

                        if target_agent in self.agents:
                            self.agents.remove(target_agent)
                        if target_agent.name in region.chat_room.users:
                            region.chat_room.users.remove(target_agent.name)
                        self.send_message(
                            "system",
                            f"{target_name} was killed by {agent.name}.",
                            region_name,
                        )

            # building structures (shelter/home)
            if action_msg.action_type == "build":
                struct = action_msg.details.get("structure_type", "").strip().lower()
                if struct in ("shelter", "home"):
                    if region.has_shelter:
                        logger.warning(
                            "%s attempted to build a shelter but one already exists.",
                            agent.name,
                        )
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
                            logger.info(
                                "%s built a shelter in %s", agent.name, region_name
                            )
                        else:
                            logger.warning(
                                "%s attempted to build a shelter but lacked resources (stone: %s, wood: %s)",
                                agent.name,
                                stones,
                                wood,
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
                        logger.info("%s built a ship and left the island.", agent.name)
                    else:
                        logger.warning(
                            "%s attempted to build a ship but lacked resources (stone: %s, wood: %s, water: %s, food: %s)",
                            agent.name,
                            stones,
                            wood,
                            water,
                            food,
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
                        logger.info(
                            "%s built a big ship; all survivors leave.",
                            agent.name,
                        )
                    else:
                        logger.warning(
                            "%s attempted to build a big ship but lacked resources (stone: %s, wood: %s, water: %s/%s, food: %s/%s)",
                            agent.name,
                            stones,
                            wood,
                            water,
                            required_water,
                            food,
                            required_food,
                        )
                else:
                    logger.warning(
                        "%s attempted to build unknown structure '%s'",
                        agent.name,
                        struct,
                    )
        # after all agents have acted, handle any danger-based random events
        self._apply_danger_events()
