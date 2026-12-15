# Test Instructions

These instructions apply under `backend/tests/` in addition to `backend/AGENTS.md` and the repository root instructions. The Python conventions in `backend/AGENTS.md` govern test code exactly as they govern production code.

Each suite has a directory of its own, so where a test lives says what it may reach: `tests/unit/` and `tests/integration/`. Both mirror the structure of `src/session_recommendation/`. A test is placed by what it needs, never by what it covers: one module's unit and integration tests live in the two suites under the same relative path.

## What needs tests

- The core library needs tests with every behavior change, feature, and bug fix: turning sessions into model inputs, building and augmenting session graphs, extracting knowledge from a trained model, the forward pass of a model, and the metrics.
- Training scripts, command-line entry points, notebooks, and one-off experiments do not, as long as they stay thin.
- `legacy/` is exempt from tests. A legacy experiment is verified by a short run instead.

## Unit tests

- One test describes one behavior, even where several assertions prove it.
- Write or update the failing test before the production code when practical.
- A unit test reaches no network, file system, GPU, experiment tracker, real clock, or unseeded randomness, as the root file requires. Whatever external behavior it needs is faked, so everything under `tests/unit/` runs on a CPU without I/O.
- Use small synthetic inputs built in the test: a handful of sessions over a few items, and models with a hidden size small enough to check a value by hand.
- Prefer real values and hand-written fakes. Use mocks only at a boundary where the interaction itself is the contract. If a test needs to patch a library's internals, the code is missing a seam.
- Assert shapes, invariants, and hand-computed values, never a number copied from a previous run.
- An assertion that something is absent proves nothing unless the same observation would report it present.

## Integration tests

- Everything that needs a real file, the sample dataset, or a real training loop is an integration test, never a unit test.
- Integration tests live under `tests/integration/` and carry the `integration` marker, which `pytest` deselects by default. Run them with `uv run pytest -m integration`.
- Each test isolates itself through what it writes under `tmp_path`, never through state another test left behind.
- A training loop in an integration test runs on a CPU, for a step or an epoch over the sample dataset, and never logs to the experiment tracker.

## Fixtures

- Fixtures are synthetic or come from the committed sample dataset. No full dataset, trained checkpoint, or credential enters the repository; a synthetic checkpoint of a few parameters, generated for a loader test, may.
