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
}

# shared random object so modules can use a single seed if desired
randomizer = random.Random()
