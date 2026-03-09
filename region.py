from messaging import ChatRoom, Message


class RegionModifier:
    def __init__(self, name: str, resource_modifiers: dict):
        self.name = name
        self.effect = resource_modifiers  # e.g., {"food": +5, "water": -2}
        self.duration = 0  # Duration in steps, 0 for permanent


class Region:
    def __init__(self):
        # Base region properties
        self.name = "Unknown"
        self.base_danger = 0
        self.base_resource = {"water": 0, "food": 0, "stone": 0, "wood": 0, "herbs": 0}
        self.true_resource = self.base_resource.copy()  # Will be modified by modifiers
        self.chat_room = ChatRoom(self.name)
        self.modifiers = []
        # whether this region has a built shelter/home; shelters neutralize
        # temperature effects for agents inside
        self.has_shelter = False

    def apply_modifiers(self, new_modifiers: list = []):
        # Add new modifiers
        self.modifiers.extend(new_modifiers)
        # Reset true resources to base before applying modifiers
        self.true_resource = self.base_resource.copy()
        for modifier in self.modifiers:
            for resource, change in modifier.effect.items():
                if resource in self.true_resource:
                    self.true_resource[resource] += change

    def natural_langauge_description(self) -> str:
        # ensure `true_resource` reflects the region's `base_resource` and any modifiers
        danger_to_text = {
            0: "safe",
            5: "slightly dangerous",
            10: "dangerous",
            20: "very dangerous",
        }
        # a shelter completely mitigates danger in the region
        effective_danger = 0 if self.has_shelter else self.base_danger
        danger_desc = "unknown"
        for threshold, desc in sorted(danger_to_text.items()):
            if effective_danger <= threshold:
                danger_desc = desc
                break
        resource_to_text = {
            0: "none",
            5: "scarce",
            20: "moderate",
            50: "abundant",
        }
        resource_indiv_text = {}
        for resource, amount in self.true_resource.items():
            for threshold, desc in sorted(resource_to_text.items()):
                if amount <= threshold:
                    resource_indiv_text[resource] = desc
                    break
        desc = f"You are in a {self.name}. "
        desc += f"The danger level here is {self.base_danger} ({danger_desc}). "
        desc += f"The resources available are: {resource_indiv_text}."
        if self.has_shelter:
            desc += " There is a shelter here protecting inhabitants from extreme temperatures."
        return desc.strip(", ")

    def step(self):
        # Update modifiers (e.g., decrease duration, remove expired modifiers)
        for modifier in self.modifiers:
            if modifier.duration > 0:
                modifier.duration -= 1
        self.modifiers = [m for m in self.modifiers if m.duration != 0]
        self.apply_modifiers()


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
        self.base_danger = 50
        self.base_resource["water"] = 20
        self.base_resource["food"] = 20
        self.base_resource["stone"] = 10
        self.base_resource["wood"] = 30
        self.base_resource["herbs"] = 30


class Cave(Region):
    def __init__(self):
        super().__init__()
        self.name = "Cave"
        self.base_danger = 30
        self.base_resource["water"] = 20
        self.base_resource["food"] = 0
        self.base_resource["stone"] = 30
        self.base_resource["wood"] = 0
        self.base_resource["herbs"] = 20


class Plains(Region):
    def __init__(self):
        super().__init__()
        self.name = "Plains"
        self.base_danger = 5
        self.base_resource["water"] = 30
        self.base_resource["food"] = 30
        self.base_resource["stone"] = 0
        self.base_resource["wood"] = 0
        self.base_resource["herbs"] = 0
