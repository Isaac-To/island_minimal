class Message:
    def __init__(self, sender: str, content: str):
        self.sender = sender
        self.content = content

class Action:
    def __init__(self, name: str, action_type: str, details: dict):
        self.name = name
        self.action_type = action_type
        self.details = details

class ChatRoom:
    def __init__(self, name: str):
        self.name = name
        self.users = []  # List of agent ids in the chat room