import torch
from tests.unit.models.session_batches import HIDDEN_SIZE

from session_recommendation.models.attention_readout import AttentionReadout
from session_recommendation.models.weight_init import WeightInit, initialize_parameters


def make_readout(softmax_attention: bool) -> AttentionReadout:
    readout = AttentionReadout(HIDDEN_SIZE, softmax_attention)
    initialize_parameters(readout, WeightInit.NORMAL, HIDDEN_SIZE, make_generator())
    return readout


def make_generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def test_attend_returns_one_vector_per_session() -> None:
    # Arrange
    readout = make_readout(softmax_attention=False)
    click_hidden = torch.randn(3, 5, HIDDEN_SIZE, generator=make_generator())
    mask = torch.tensor([[True] * 5, [True] * 2 + [False] * 3, [True] + [False] * 4])

    # Act
    attended = readout.attend(click_hidden, mask)

    # Assert
    assert attended.shape == (3, HIDDEN_SIZE)


def test_attend_ignores_padded_clicks() -> None:
    # Arrange
    readout = make_readout(softmax_attention=False)
    click_hidden = torch.randn(1, 4, HIDDEN_SIZE, generator=make_generator())
    mask = torch.tensor([[True, True, False, False]])
    altered = click_hidden.clone()
    altered[:, 2:] += 100.0

    # Act
    original_result = readout.attend(click_hidden, mask)
    altered_result = readout.attend(altered, mask)

    # Assert
    assert torch.equal(original_result, altered_result)


def test_last_click_hidden_picks_last_real_position() -> None:
    # Arrange
    click_hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    mask = torch.tensor([[True, True, True], [True, False, False]])

    # Act
    last = AttentionReadout.last_click_hidden(click_hidden, mask)

    # Assert
    assert torch.equal(last, torch.stack([click_hidden[0, 2], click_hidden[1, 0]]))
