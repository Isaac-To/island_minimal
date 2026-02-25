# Island Survival Simulation

This is a small Python simulation of a deserted-island survival scenario. The world
contains multiple AI-driven agents who live in different regions (Beach, Forest,
Cave, Plains), communicate with each other, and perform actions like gathering
resources, eating, and drinking. The AI is powered by the OpenAI API and is used
for generating names, backstories, chat messages, and deciding agent actions.

There is no web UI; the simulation runs from a CLI entrypoint and is aimed at
exploring emergent behaviour, testing AI integration, and serving as an
educational sandbox.

## Key Components

- `main.py` – minimal command‑line entrypoint. Creates a `World` instance and
  runs a few simulation steps. Most logic lives in other modules.
- `config.py` – environment/configuration loading and a shared `random.Random`
  instance for deterministic behaviour.
- `ai_client.py` – wraps the OpenAI client and provides helper functions for
  parsing responses.
- `agent.py` – defines the `Agent` class and its AI‑powered behaviour methods.
- `world.py` – defines the `World` class and the step loop where agents speak
  and act.
- `region.py` – base `Region` class plus concrete subclasses (`Beach`, `Forest`,
  `Cave`, `Plains`). Regions track base resources, modifiers, and maintain a
  `ChatRoom` for agents.
- `messaging.py` – simple data classes for `Message`, `Action`, and `ChatRoom`
  used throughout the simulation.

## Getting Started

### Requirements

- Python 3.13 (a virtual environment is strongly recommended).
- Dependencies are minimal. At the moment they include `openai` and
  `python-dotenv`; add any additional packages to `requirements.txt` if needed.

### Environment

Create a `.env` file at the project root with these variables:

```env
AI_API_KEY=your_openai_api_key
AI_ENDPOINT=https://api.openai.com/v1   # optional
MODEL=gpt-4.1                          # optional
```

`dotenv.load_dotenv()` in `main.py` loads the file automatically, and the
variables can also be provided directly via the environment.

### Installation

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if you add dependencies
```

### Running the Simulation

```sh
python main.py
```

The default configuration creates five agents and runs a single communication
step followed by an action step. You can change the number of agents by editing
the constructor call in `main.py` or by extending the CLI to accept arguments.
You can also run a step manually in the REPL:

```sh
python -c "from main import World; w=World(3); w.step()"
```

### Testing

Although there is no test runner configured, tests use `pytest`. Run them like
this:

```sh
python -m pytest tests
```

Hunger and thirst mechanics, as well as agent-world interactions, are covered
by the existing tests.

## Development Notes

- The simulation uses a shared random seed (`config.RNG`). Tests can override it
  for deterministic behaviour.
- Agents track hunger and thirst that rise each step and can reduce health if
  they reach critical levels; starving/dehydrating agents die and broadcast a
  death message.
- OpenAI API calls are deeply coupled into `Agent` methods. For offline
  development or faster testing, you may want to mock the client or abstract it
  further.
- Several TODOs exist in the codebase (e.g. `Agent.condense_memory`) and there
  is room for features like multi-step world loops, more complex AI prompts,
  or a web UI.
