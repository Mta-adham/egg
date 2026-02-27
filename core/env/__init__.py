import os
from pathlib import Path

from dotenv import load_dotenv


def _get_required_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise ValueError(f"Required environment variable {key} is not set")
    return value


# Only load .env if it exists (for local development)
current_dir = Path(__file__).parent
env_path = current_dir / ".env"
if env_path.exists():
    load_dotenv(env_path)

WANDB_API_KEY = _get_required_env("WANDB_API_KEY")
TEST_CHANNEL_ID = _get_required_env("TEST_CHANNEL_ID")
CHANNEL_ID = _get_required_env("CHANNEL_ID")
SLACK_TOKEN = _get_required_env("SLACK_TOKEN")


ENV_DICT = {
    "WANDB_API_KEY": WANDB_API_KEY,
    "TEST_CHANNEL_ID": TEST_CHANNEL_ID,
    "CHANNEL_ID": CHANNEL_ID,
    "SLACK_TOKEN": SLACK_TOKEN,
}
