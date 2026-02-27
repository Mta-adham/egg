from slack_sdk import WebClient

from ..env import CHANNEL_ID, SLACK_TOKEN, TEST_CHANNEL_ID


class SlackClient:
    def __init__(self, test_mode: bool = True):
        self.client = WebClient(token=SLACK_TOKEN)
        self.channel_id = TEST_CHANNEL_ID if test_mode else CHANNEL_ID

    def send_message(self, message: str, username: str = "Eggseer Bot"):
        self.client.chat_postMessage(
            channel=self.channel_id, text=message, username=username
        )
