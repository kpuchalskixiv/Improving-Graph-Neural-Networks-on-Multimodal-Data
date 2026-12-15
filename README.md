# Improving Graph Neural Networks for Multimodal Data
 These days, session based recommendation is common across many e-commerce plat
forms and other websites where user behind the session is anonymous, yet it aims
 to predict his further interactions. There have already been many studies trying to
 solve the problem, one particular class of them models each session as graph and ap
plies a Graph Neural Network (GNN) to capture session’s preference and return list
 of recommendations. In this thesis we propose on how to improve efficiency of those,
 by identifying information regarding multimodal nature of sessions. With use of
 Gaussian Mixtures we analyse user’s behaviour and provide insight into what we as
sume is multimodality in case of session data. Suggested solution introduces method
 of applying extracted knowledge into the GNN at its core by modifying adjacency
 matrix of each session graph, greatly improving quality of recommendations.

# Paper
Full thesis attached as PDF.

# Source Code
Python package `session_recommendation` under `backend/`, managed with [`uv`](https://docs.astral.sh/uv/), as well as notebooks with potential usage and analysis of results in `backend/notebooks/`.
Code based on  [Session-based Recommendation with Graph Neural Networks](https://arxiv.org/abs/1811.00855) available at https://github.com/CRIPAC-DIG/SR-GNN/tree/master, updated with newer version of `torch` as well as `pytorch-lightning`.

The package is split by domain, under `backend/src/session_recommendation/`:

| Subpackage | Holds |
|---|---|
| `data/` | click-log preprocessing, split loading, validation split, item count, batch sampler, item categories |
| `session_graph/` | sessions as graphs, adjacency, the dataset that yields whole batches |
| `models/` | the `SessionRecommender` protocol, a shared gated-graph backbone, SR-GNN, TAGNN |
| `knowledge/` | item clusters (GMM, k-means, categories) and their saved artifact |
| `enrichment/` | cluster- and item-distance adjacency, noise injection |
| `evaluation/` | hit@k and MRR@k |
| `training/` | the Lightning module, trainer and W&B logger |
| `experiments/` | the command-line entry points, run configuration, run loading (new runs and runs of the thesis code from W&B) |
| `legacy/` | the preliminary studies `gm_gnn`, `switch_case`, `item2vec`, built on the core |

# Setup
```bash
cd backend
uv sync
uv run pre-commit install
```
Development rules for humans and coding agents live in `AGENTS.md` files at the repository root, in `backend/`, and in `backend/tests/`.

# Usage
Run everything from `backend/`. Each command takes `--help` for its flags.

The method is a two-pass pipeline. The first pass trains a plain model, knowledge (clusters of its item embeddings) is extracted from it, and the second pass trains a model whose session graphs the knowledge enriches. On the sample click log:
```bash
uv run preprocess --dataset sample --source ../datasets/sample_train-item-views.csv   # writes datasets/sample/
uv run train-baseline --dataset sample                          # logs the run id; writes outputs/runs/<run_id>/
uv run extract-knowledge --run <run_id> --algorithm gmm --clusters 4   # writes outputs/knowledge/<run_id>-gmm-4/
uv run train-enriched --dataset sample --enrichment cluster-distance --knowledge ../outputs/knowledge/<run_id>-gmm-4
```
`train-baseline` and `train-enriched` take `--model srgnn|tagnn`. `train-enriched` also offers `--enrichment item-distance` (with `--embeddings-run`) and noise injection (`--augment-noise-p` with `--augment-std`, and `--augment-mean`). Runs are deterministic per `--seed`, so repeated runs need distinct seeds. Runs write `config.json` and `checkpoints/` to `outputs/runs/<run_id>/`, knowledge to `outputs/knowledge/`; both are gitignored. Logging to W&B is opt-in with `--tracking wandb`.

The preliminary studies run as modules:
```bash
uv run python -m session_recommendation.legacy.gm_gnn --knowledge <knowledge dir>
uv run python -m session_recommendation.legacy.switch_case --run <run_id> --gmm-clusters 4
uv run python -m session_recommendation.legacy.item2vec
```

Notebooks in `backend/notebooks/` show example runs (`run_all.ipynb`), and evaluation based on W&B (`final_results.ipynb`).

## Differences from the thesis code
- `--augment-prenormalize-distances` looked the cluster affinity up by session position; it now looks it up by cluster label (a bug fix), so results with it differ from the thesis.
- The accelerator is `auto` instead of hard-coded CUDA, and runs are seeded (`--seed`).
- The item count is derived from the data instead of hard-coded per dataset.
- Batch trimming no longer drops the last clicks of the longest sessions.
- Training and validation use every session: the thesis skipped the last partial batch of both (through `limit_*_batches` to work around its sampler's length), and SR-GNN also dropped the partial train batch.
- Preprocessing parses dates as UTC.
- A non-hybrid model builds no unused transform.
- TAGNN `session_embeddings` applies the softmax attention that its scoring uses; the thesis's skipped it.
- Item2Vec trains on the renumbered train sessions, where the thesis trained on the raw clicks of all sessions, so its vectors differ.

# Weights & Biases
W&B project with all experiments I have ran over the course developing the thesis. Quite messy
https://wandb.ai/kpuchalskixiv/GNN_master?workspace=user-kpuchalskixiv
