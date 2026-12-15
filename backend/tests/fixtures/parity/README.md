# Parity fixtures

Outputs of the thesis datasets (`SRGNN_Map_Dataset`, `Clusters_Matrix_Dataset`, `Augment_Matrix_Dataset`
of the thesis code on `main` at commit `84d25e1` (package `multimodal_gnn`), which can no longer be regenerated in-tree) on the first 50 prefix examples of the `sample` dataset, recorded
on 2026-12-04. `tests/integration/test_parity.py` asserts that the session-graph datasets and the
enrichment builders reproduce them.

- `inputs.npz`: the 50 sessions (flat `clicks` and `session_lengths`) and their `targets`, produced by
  `preprocess_click_log` on `datasets/sample_train-item-views.csv`; seeded synthetic `item_embeddings`
  (float32, hidden size 8), `item_labels` and `cluster_centers` standing in for extracted knowledge;
  `clip_threshold` and the `batch_boundaries` (five batches of 10 consecutive sessions, then the synthetic one).
- `thesis_batches.npz`: per variant (`srgnn`, `cluster_{raw,degree,clipped}`, `item_{raw,degree,clipped}`)
  and batch, the thesis `items`, `adjacency` (float32), `alias_indices`, `mask` and `targets`, under keys
  `<variant>_batch<k>_<field>`. Cluster and item variants use p=1, no noise, no prenormalized distances.

The generator, `generate_parity_fixtures.py`, lives outside the repository because it imports the thesis
modules, which are deleted in the restructure's last phase. To keep the thesis batch trimming correct, it
appends a longer, never-queried session to the thesis datasets, since that trimming drops real clicks
when no column of the batch is all padding.

The sessions are the 50 sample examples plus one synthetic 12-click session with repeated items and a
loop, recorded as a sixth batch of its own (`batch_boundaries` in `inputs.npz`). `clip_threshold` is the
median inverse distance between item embeddings, so clipping bites on part of the weights.
