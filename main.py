"""Minimal CLI entrypoint for the island simulation.

All runtime logic has been moved to modules; this file just wires them up so the
project can still be run with `python main.py` as before.
"""

import logging

from ai_client import create_client
from world import World

logger = logging.getLogger(__name__)


def main():
    client = create_client()
    world = World(agent_count=5, client=client)
    for step in range(3):
        if not world.agents:
            logger.info("All agents have left or died; ending simulation.")
            break
        logger.info("\n--- Step %s ---", step+1)
        world.step()


if __name__ == "__main__":
    main()
