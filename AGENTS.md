# Development Instructions

These instructions apply to the entire repository.

This repository holds research code for session-based recommendation. Its first experiment is the master thesis in `ImprovingGraphNeuralNetworksforMultimodalData.pdf`: knowledge extracted by a first training pass (clusters of item embeddings) enriches a second training pass of a graph neural network. `backend/` holds the Python package and the notebooks that analyse results (`backend/notebooks/`), and `datasets/` the sample click log.

## Project status

This is academic research code. Nothing is published as a library and nobody depends on its shape, so no change owes compatibility with an earlier shape of the code, its configuration, or its file layout. Design every change for the contract it should have. Compatibility shims, deprecation machinery, and migration paths are refused.

## Where the rest of the contract lives

This file holds what has to be true before any file is read. A rule lives in exactly one file and is never stated twice; a row below is a pointer, never a summary.

| Where | Read when | What it holds |
|---|---|---|
| `backend/AGENTS.md` | A change anywhere under `backend/` | Toolchain, dependency pinning, Python conventions, comment discipline, architecture, and verification |
| `backend/tests/AGENTS.md` | A change under `backend/tests/`, and any change to code that needs tests | Test policy, which code needs tests, and the unit and integration suites |

## Critical repository rules

- **Everything written in the repository and around it is in English**: identifiers, comments, documentation, commit messages, branch names, and pull requests, whatever language the task was discussed in.
- Never commit directly on `main` or `master`. Branch first, named `<type>/<short-description>` with `feat`, `fix`, `docs`, or `chore` as the type.
- Preserve unrelated changes in the working tree. Stage only files that belong to the current task.
- Make architectural decisions before implementation. Keep changes small, reviewable, and aligned with the boundaries in `backend/AGENTS.md`.

## Documentation and test obligations

- Before using or changing a library, framework, CLI, or external API, consult its latest official documentation. Prefer official project documentation and upstream repositories over recollection or secondary sources.
- Pin every dependency to an exact version, and never float one. `backend/AGENTS.md` states how.
- Unit tests are part of every behavior change, feature, and bug fix in the core library; `backend/tests/AGENTS.md` states what counts as core library. Test observable behavior and invariants rather than private implementation details.
- Tests are fast, isolated, repeatable, order-independent, and safe to run in parallel: no real clocks, unseeded randomness, shared mutable fixtures, sleeps, network calls, GPUs, or file system. A suite earns an exception only where `backend/tests/AGENTS.md` states one.
- Update affected durable documentation in the same change set as the behavior it describes. Stale guidance is a defect.
- The root `README.md` is durable documentation too: a change that makes one of its claims true or false, about status, setup, usage, or results, updates it in the same change set.

## Architecture

- Each stack owns its own directory, build contract, and lock file.
- Prefer direct, explicit dependencies and small interfaces. Introduce an abstraction only for a current need, such as a second model or a second source of extracted knowledge that has to plug into the same place.
- A rule or contract arrives with the first code it governs, never ahead of it. A convention in an `AGENTS.md` file or a package laid out in advance is a guess about code that does not exist yet.
- Keep a directory small enough to be one thing. Around fifteen files is the point to ask whether it still holds one concept, and to give each concept its own subdirectory if not. A directory whose files genuinely are one concept stays flat past that number. A test directory mirrors the structure of the code it covers.

## Secrets

- Credentials such as the Weights & Biases API key live in the environment or in files outside version control, never in source, notebooks, or committed configuration.

## Dependency discipline

- Prefer the standard library before adding a package. Every new package has a clear purpose stated in the change that adds it.
- Move a dependency pin only in a change whose purpose is the update. A pin being behind is never fixed inside an unrelated change.
- Optimize only after measurement.

## Before handing a change back

- Run the verification `backend/AGENTS.md` § *Verification* names.
- Inspect the final diff for secrets, unrelated edits, generated files such as checkpoints and run logs, and boundary violations.
