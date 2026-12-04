import pytest
import torch
from tests.unit.models.session_batches import HIDDEN_SIZE, ITEM_COUNT, build_batch

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.tagnn import TAGNN
from session_recommendation.models.weight_init import WeightInit


def make_model(hybrid: bool = True, seed: int = 0) -> TAGNN:
    config = RecommenderConfig(
        hidden_size=HIDDEN_SIZE, propagation_steps=2, hybrid=hybrid, weight_init=WeightInit.NORMAL
    )
    return TAGNN(config, ITEM_COUNT, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("hybrid", [True, False])
def test_output_shapes_exclude_padding_item(hybrid: bool) -> None:
    # Arrange
    model = make_model(hybrid)
    batch = build_batch()

    # Act
    scores = model.score(batch)
    session = model.session_embeddings(batch)

    # Assert
    assert scores.shape == (3, ITEM_COUNT - 1)
    assert session.shape == (3, HIDDEN_SIZE)
    assert model.item_embeddings().shape == (ITEM_COUNT, HIDDEN_SIZE)


def test_scores_are_float32_despite_float16_product() -> None:
    # Arrange
    model = make_model()

    # Act
    scores = model.score(build_batch())

    # Assert
    assert scores.dtype == torch.float32


def test_same_generator_seed_gives_same_weights_and_different_seed_differs() -> None:
    # Arrange / Act
    first, second, other = make_model(seed=1), make_model(seed=1), make_model(seed=2)

    # Assert
    for (name, left), right in zip(first.state_dict().items(), second.state_dict().values(), strict=True):
        assert torch.equal(left, right), name
    assert not torch.equal(first.item_embeddings(), other.item_embeddings())


def test_initial_item_embeddings_replace_weights() -> None:
    # Arrange
    initial = torch.ones(ITEM_COUNT, HIDDEN_SIZE)
    config = RecommenderConfig(
        hidden_size=HIDDEN_SIZE, propagation_steps=1, hybrid=True, weight_init=WeightInit.UNIFORM
    )

    # Act
    model = TAGNN(config, ITEM_COUNT, initial_item_embeddings=initial, generator=torch.Generator().manual_seed(0))

    # Assert
    assert torch.equal(model.item_embeddings(), initial)
