# Backend Development Instructions

These instructions apply under `backend/` in addition to the repository root instructions. They hold for `backend/src/` and `backend/tests/` alike; `backend/tests/AGENTS.md` adds what holds for the suites. Nothing here is restated there.

## Toolchain and dependencies

- The Python version is the one `.python-version` names and `requires-python` in `pyproject.toml` allows. Use language features that version supports.
- `uv` owns the environment and every dependency. Add with `uv add`, sync with `uv sync`, and run every tool through `uv run`. Never install with `pip` into a system or user interpreter.
- Pin every direct dependency to an exact version (`==`) in `pyproject.toml`, development dependencies included. `uv.lock` fixes the transitive closure and is committed in the same change that moves a pin; review its diff, because that is the part a direct pin never shows.
- `required-version` under `[tool.uv]` in `pyproject.toml` is the one statement of the uv version, as a range within one minor version. The `uv_build` pin in `[build-system]` is exact, at the range's lower bound. The two move together by hand in one change.
- Never resolve a conflict in `uv.lock` by hand. Take `main`'s `uv.lock`, keep the branch's resolved `pyproject.toml`, and regenerate the lock with `uv lock`.
- The toolchain is `pytest` for tests, `ruff` for linting, import order, and formatting, and `pyright` in basic mode for type checking. Their configuration lives in `pyproject.toml`, and nowhere else.
- `pre-commit` formats and lints every commit, from `.pre-commit-config.yaml` at the repository root. Its hooks call the tools through `uv run`, so a commit checks with exactly the versions `uv.lock` pins, and they check only the staged files: code that predates the toolchain is brought up to it the first time a change touches it. Install the git hook once per clone with `uv run pre-commit install` from `backend/`, and never bypass it with `--no-verify`.
- When a tool can enforce a rule, configure the tool rather than adding prose here. Prose is for what a tool cannot decide: architecture, naming, and the reasoning behind a constraint.

## Python conventions

These govern every `.py` file under `backend/`, production and test code alike.

- Follow PEP 8 as `ruff format` applies it. Never hand-format against the formatter.
- Annotate every function signature. Code passes `pyright` without blanket `# type: ignore`; suppress a diagnostic only on the line that needs it, with the rule name and the concrete reason.
- Use domain-correct, descriptive names for modules, classes, functions, parameters, and variables. Avoid abbreviations except established terms such as `GNN`, `GMM`, `MRR`, `URL`, and conventional tensor dimension names in shape-heavy code.
- Name a function after the behavior it performs or the result it returns. Avoid vague verbs such as `handle`, `process`, `manage`, or `do`.
- Do not rely on a module name to disambiguate a class name that is ambiguous on its own.
- Use absolute imports from the `session_recommendation` package. No wildcard imports, and no import aliases beyond established ecosystem conventions such as `np`, `pd`, and `pl`.
- Mark a module-private name with a leading underscore. A module's public surface is the names a caller outside it is meant to use; keep it small.
- Prefer immutable values for data and configuration: `@dataclass(frozen=True, slots=True)` or an equivalent. Use a mutable class only where identity and lifecycle matter, such as a `torch.nn.Module`.
- Do not use `None` to encode several states. Model absence and failure explicitly when they carry meaning.
- Give every `Enum` member an explicit value, and never reorder, renumber, or reuse one, so a value stored in a run's configuration cannot silently change meaning.
- Return read-only views or immutable collections when callers must not mutate state.
- Prefer guard clauses over deep nesting.
- Express work over a sequence as a comprehension or a generator expression rather than a loop around an accumulator. Keep the loop when the body has a side effect or produces several unrelated results in one pass. A comprehension must never be the place a side effect happens.
- Keep functions small enough to read as one sequence of decisions. When a body needs a comment to announce its next stage, extract a named function instead.
- Take randomness from an explicitly seeded generator passed in by the caller, such as `numpy.random.Generator` or `torch.Generator`, never from global random state, so a run and a test can be repeated.
- Log through `logging.getLogger(__name__)`, never `print`. A variable part of a message is a `%` argument, never an f-string, `str.format`, or concatenation. Metrics go to the experiment tracker, not to the log.
- Choose the level by what happened. `CRITICAL`: the run stops and the command exits non-zero. `ERROR`: a clear failure the run still completes around. `WARNING`: something that should not happen but that the run carries on past. `INFO`: a checkpoint showing the run is going as expected. `DEBUG`: everything else.
- Catch an exception only to add context, translate it at a boundary, or clean up. Chain with `raise ... from error` so the cause survives.

## Comments and docstrings

- A comment carries what the code cannot: a non-obvious constraint, a workaround and what it works around, a tensor shape that the code does not make visible, or a decision a later reader would otherwise undo. Never narrate what the next line does; rename or extract instead.
- Write a docstring where a contract is not visible from the signature: an interface a model or a data source implements, an invariant, or behavior with side effects or failure modes worth stating. Do not add docstrings mechanically to every function, and never write one that restates the name.
- A test function is the one exception: it carries `# Arrange`, `# Act`, and `# Assert` markers.
- Keep a comment true when the change makes it false; do not rewrite comments the task did not touch.

## Notebooks

- Never load a notebook's raw content into an agent's context: no reading, `cat`, `head`, or `grep` of an `.ipynb` file, by an agent or the subagents it dispatches. Cell outputs can be massive and burn through tokens.
- Inspect a notebook through a script that prints only its cell sources, one cell at a time, and review a change to one as a diff of cell sources. Clear outputs before reading or editing, and execute cells only through a script that reports pass or fail and the last line of a traceback.
- Commit notebooks with their outputs cleared.

## Architecture

- The importable code lives in the `session_recommendation` package under `backend/src/`. Training scripts, command-line entry points, and notebooks are thin: they parse arguments, build configuration, and wire the library together, and hold no modelling, data, or evaluation logic.
- Dependencies point from entry points into the library, never back. Library code never parses command-line arguments, reads environment variables, or builds file paths from a dataset name on its own; what it needs is passed in.
- The package splits by domain: `data/`, `session_graph/`, `models/`, `knowledge/`, `enrichment/`, `evaluation/`, `training/`, `experiments/`, and `legacy/`. Dependencies run `experiments` and `legacy` → any core package; `training` → `models`, `evaluation`; `models`, `enrichment` → `session_graph`; `enrichment` → `knowledge`; `session_graph` → `data`.
- Core, which is everything but `legacy/`, never imports `legacy/`.
- A new model family is a module in `models/` plus, where it needs one, a builder in `enrichment/`. Noise injection and loading earlier W&B runs stay in core.
- The experiment tracker, file formats, and checkpoint locations stay at the edges that read and write them, so the models, the data pipeline, and the metrics run without them.

## Verification

Run these from `backend/` before handing a change back, and fix what they report about the files the change touches rather than suppressing it:

```bash
uv run ruff format
uv run ruff check
uv run pyright
uv run pytest
uv run pre-commit run
```
