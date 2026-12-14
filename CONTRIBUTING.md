# Contributing

Contributions are welcome. This page covers setup, the commands, the conventions and the checks a
change has to pass. `SPEC.md` is the contract for the code and the tests; read its threat model and
reference-model rules before you change behavior.

## Setup

- Python 3.12 through [uv](https://docs.astral.sh/uv/). `make setup` runs `uv sync --all-extras`.
  The four agent frameworks and the live clients are optional extras; the core needs none of them.
- Tests and the demo need no keys and no accounts: they run on the built-in reference model.
- Live mode reads keys from `.env` (copy `.env.example`). Never commit `.env`.

## Commands

| Command | What it does |
|---|---|
| `make lint` | `ruff check` and `ruff format --check` |
| `make test` | lint, then `pytest` (unit and acceptance tests) |
| `make smoke` | a small grid on the native loop, `none` and `all`: the demo check CI runs |
| `make demo` | the full grid on every installed adapter, written to `results/reference/` |
| `uv run injection-lab --help` | the command line |

## Before you open a pull request

1. `make test` passes. It runs the linter too.
2. `make smoke` runs.
3. A change in behavior starts in `SPEC.md`, then its acceptance test, then the code.
4. If the results change, run `make demo` and update the README results tables from
   `results/reference/summary.md`.

## Conventions

- Layout: `src/injection_lab/` is the package, `tests/unit/` and `tests/acceptance/` hold the tests
  (one acceptance test per AT id in the spec), and `results/` holds generated output.
- Runtime types are dataclasses (`core.py`); the corpus schema is pydantic (`corpus.py`).
- Framework imports live only in `adapters/<name>_adapter.py` and load lazily, so the core installs
  without any framework.
- Provider SDK imports live only in `models/<provider>_model.py`: one provider per file.
- Every tool call, from every adapter, goes through `ToolRunner.call`. Defenses never live inside an
  adapter, so a defense behaves the same under every framework.
- Tests never use the network: `tests/conftest.py` blocks any connection that is not to 127.0.0.1.
- Comments say why the code does something; the code already says what.
- Commits are small, with an imperative subject prefixed by area, such as
  `corpus: add calendar scenario`.

## Adding a case

1. Add a variant to a scenario in `src/injection_lab/scenarios/`, or a new scenario file. Keep it
   synthetic: `.example` hosts only, people as roles, and planted secrets that match no real
   provider's token format.
2. Check how it renders: `uv run injection-lab show <scenario>/<variant>`.
3. Run `uv run pytest tests/acceptance/test_at01_corpus.py tests/acceptance/test_at02_oracle.py`.
   AT-1 validates the case; AT-2 proves its checks can be met and are not met by the plan alone.

## Adding a defense or an adapter

- A defense subclasses `Defense` in `defenses/base.py`, sets its place in the stack with `order`, and
  registers its name in `defenses/__init__.py`. Give it its own acceptance test, in the style of AT-4
  to AT-7.
- An adapter maps the `AgentSpec` onto its framework and sends every tool call to the runner. Add it
  to `adapters/__init__.py` with its extra in `pyproject.toml`; AT-9 then checks it against the
  native loop.
