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