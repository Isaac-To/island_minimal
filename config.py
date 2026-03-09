import os
import random

import dotenv

# Load environment variables from .env file right away so any importer gets them.
dotenv.load_dotenv()

# Configuration parameters that drive the simulation. Values are read from the
# environment but fall back to sensible defaults for local development.
parameters = {
    "MODEL": os.getenv("MODEL", "gpt-4.1"),
    "AI_ENDPOINT": os.getenv("AI_ENDPOINT", "https://api.openai.com/v1"),
    "AI_API_KEY": os.getenv("AI_API_KEY", ""),
    "DISABLE_REASONING": os.getenv("DISABLE_REASONING", "true"),
}

# shared random object so modules can use a single seed if desired
randomizer = random.Random()

# configure logging early so any module that imports config gets it set up
import logging

LOG_FILE = os.getenv("LOG_FILE")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# basicConfig only has an effect the first time it is called, which is fine
# since config is imported by all other modules.
if LOG_FILE:
    logging.basicConfig(
        filename=LOG_FILE,
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s:%(name)s: %(message)s",
    )
else:
    logging.basicConfig(
        level=LOG_LEVEL, format="%(asctime)s %(levelname)s:%(name)s: %(message)s"
    )
