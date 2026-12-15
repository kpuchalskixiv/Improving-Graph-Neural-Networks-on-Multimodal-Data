"""Item2Vec: word2vec over sessions, as the thesis's preliminary initial item embeddings."""

import numpy as np
from gensim.models import Word2Vec

# The thesis values: a wide window, a high learning rate, and every item kept regardless of count.
_WINDOW = 15
_LEARNING_RATE = 0.035
_MIN_COUNT = 0
_SEED_BOUND = 2**31 - 1


def normalize(embeddings: np.ndarray, new_mean: float = 0.0, new_std: float = 1.0) -> np.ndarray:
    """Shift and scale by the mean and standard deviation of all entries, not per row."""
    return (embeddings + (new_mean - embeddings.mean())) * (new_std / embeddings.std())


def initial_item_embeddings(
    sequences: list[list[int]], item_count: int, hidden_size: int, rng: np.random.Generator, epochs: int
) -> np.ndarray:
    """Float array [item_count, hidden_size] of normalized Item2Vec vectors.

    Items that occur in `sequences` get their trained vector; the others, padding item 0
    included, get standard-normal rows. gensim is deterministic only with one worker and a fixed
    `PYTHONHASHSEED` in the launching environment, so repeated runs match only when that is set.
    Raises ValueError when a sequence holds an item id outside `[1, item_count)`.
    """
    if any(not 0 < item < item_count for sequence in sequences for item in sequence):
        raise ValueError(f"item ids in the sequences must lie in [1, {item_count})")
    vectors = _train_item_vectors(sequences, hidden_size, rng, epochs)
    embeddings = rng.standard_normal((item_count, hidden_size))
    if vectors:
        trained_items = np.fromiter(vectors, dtype=int)
        embeddings[trained_items] = normalize(np.stack(list(vectors.values())).astype(np.float64))
    return embeddings


def _train_item_vectors(
    sequences: list[list[int]], hidden_size: int, rng: np.random.Generator, epochs: int
) -> dict[int, np.ndarray]:
    corpus = _permuted_corpus(sequences, rng)
    if not corpus:
        return {}
    model = Word2Vec(
        sentences=corpus,
        vector_size=hidden_size,
        alpha=_LEARNING_RATE,
        window=_WINDOW,
        min_count=_MIN_COUNT,
        epochs=epochs,
        workers=1,
        seed=int(rng.integers(_SEED_BOUND)),
    )
    return {item: model.wv[str(item)] for item in sorted({item for sequence in sequences for item in sequence})}


def _permuted_corpus(sequences: list[list[int]], rng: np.random.Generator) -> list[list[str]]:
    """`int(sqrt(length))` random orderings of each session: Item2Vec treats a session as a set."""
    return [
        [str(item) for item in rng.permutation(sequence)]
        for sequence in sequences
        for _ in range(int(np.sqrt(len(sequence))))
    ]
