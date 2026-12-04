import pytest
import torch
from tests.unit.models.session_batches import HIDDEN_SIZE, ITEM_COUNT, build_batch

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.weight_init import WeightInit


def make_config(weight_init: WeightInit = WeightInit.UNIFORM, hybrid: bool = True) -> RecommenderConfig:
    return RecommenderConfig(hidden_size=HIDDEN_SIZE, propagation_steps=2, hybrid=hybrid, weight_init=weight_init)


def seeded(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("hybrid", [True, False])
def test_output_shapes_exclude_padding_item(hybrid: bool) -> None:
    # Arrange
    model = SRGNN(make_config(hybrid=hybrid), ITEM_COUNT, generator=seeded())
    batch = build_batch()

    # Act
    scores = model.score(batch)
    session = model.session_embeddings(batch)

    # Assert
    assert scores.shape == (3, ITEM_COUNT - 1)
    assert session.shape == (3, HIDDEN_SIZE)
    assert model.item_embeddings().shape == (ITEM_COUNT, HIDDEN_SIZE)


def test_non_hybrid_model_has_no_hybrid_transform_parameters() -> None:
    # Arrange / Act
    model = SRGNN(make_config(hybrid=False), ITEM_COUNT, generator=seeded())

    # Assert
    assert not any("hybrid_transform" in name for name, _ in model.named_parameters())


def test_same_generator_seed_gives_same_weights_and_different_seed_differs() -> None:
    # Arrange / Act
    first = SRGNN(make_config(), ITEM_COUNT, generator=seeded(1))
    second = SRGNN(make_config(), ITEM_COUNT, generator=seeded(1))
    other = SRGNN(make_config(), ITEM_COUNT, generator=seeded(2))

    # Assert
    for (name, left), right in zip(first.state_dict().items(), second.state_dict().values(), strict=True):
        assert torch.equal(left, right), name
    assert not torch.equal(first.item_embeddings(), other.item_embeddings())


def test_initial_item_embeddings_replace_weights_and_stay_trainable() -> None:
    # Arrange
    initial = torch.arange(ITEM_COUNT * HIDDEN_SIZE, dtype=torch.float32).reshape(ITEM_COUNT, HIDDEN_SIZE)

    # Act
    model = SRGNN(make_config(), ITEM_COUNT, initial_item_embeddings=initial, generator=seeded())

    # Assert
    assert torch.equal(model.item_embeddings(), initial)
    assert model.item_embedding.weight.requires_grad


def test_initial_item_embeddings_with_wrong_shape_are_rejected() -> None:
    # Arrange
    initial = torch.zeros(ITEM_COUNT - 1, HIDDEN_SIZE)

    # Act / Assert
    with pytest.raises(ValueError, match="initial_item_embeddings"):
        SRGNN(make_config(), ITEM_COUNT, initial_item_embeddings=initial, generator=seeded())


def test_scores_are_session_embedding_dot_items() -> None:
    # Arrange
    model = SRGNN(make_config(), ITEM_COUNT, generator=seeded())
    batch = build_batch()

    # Act
    scores = model.score(batch)

    # Assert
    expected = model.session_embeddings(batch) @ model.item_embeddings()[1:].T
    assert torch.allclose(scores, expected)
