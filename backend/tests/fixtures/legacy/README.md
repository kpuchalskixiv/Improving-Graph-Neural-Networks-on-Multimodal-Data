# Legacy run fixtures

Three tiny runs trained by the thesis code (`SRGNN_model`, `TAGNN_model`; thesis code on `main` at commit
`84d25e1`, package `multimodal_gnn`, which can no longer be regenerated in-tree), laid out as the thesis stored them (`wandb_runs` stands for the thesis `wandb` folder, which `.gitignore` excludes): `wandb_runs/<run folder>/files/config.yaml` and
`checkpoints/<short id>/checkpoints/<file>.ckpt`. Hidden size 4, 6 items (`n_node=6`), seeded, one
optimizer step on one batch, recorded on 2026-12-04.

| Short id | Model | Hybrid | Weight init |
|---|---|---|---|
| `abc123` | SR-GNN | yes | uniform |
| `def456` | SR-GNN | no | normal |
| `ghi789` | TAGNN | yes | xavier_normal |

`expected.npz` holds the four sessions (flat `clicks` and `session_lengths`) and their `targets`, and for each run
the thesis scores on them under `scores_<short id>`. The scores come from `SRGNN_Map_Dataset` batches fed to the
thesis `forward`. `tests/integration/experiments/test_legacy_run_loading.py` asserts that the new loader reproduces
them.

The generator, `generate_legacy_fixture.py`, lives outside the repository because it imports the thesis modules,
which are deleted in the restructure's last phase. The checkpoints unpickle without those modules.
