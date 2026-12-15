import pytest
import torch
from torch import nn

from session_recommendation.models.weight_init import NORMAL_STANDARD_DEVIATION, WeightInit, initialize_parameters

SIZE = 64


class MatrixAndVector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.zeros(SIZE, SIZE))
        self.vector = nn.Parameter(torch.zeros(SIZE * SIZE))


def initialized(weight_init: WeightInit, seed: int = 0) -> MatrixAndVector:
    module = MatrixAndVector()
    initialize_parameters(module, weight_init, SIZE, torch.Generator().manual_seed(seed))
    return module


def test_uniform_stays_within_inverse_sqrt_hidden_size() -> None:
    # Arrange
    bound = SIZE**-0.5

    # Act
    module = initialized(WeightInit.UNIFORM)

    # Assert
    assert module.matrix.abs().max() <= bound
    assert module.vector.abs().max() <= bound
    assert module.matrix.abs().max() > 0.9 * bound


def test_normal_uses_fixed_standard_deviation_for_matrices_and_vectors() -> None:
    # Arrange / Act
    module = initialized(WeightInit.NORMAL)

    # Assert
    assert module.matrix.std().item() == pytest.approx(NORMAL_STANDARD_DEVIATION, rel=0.1)
    assert module.vector.std().item() == pytest.approx(NORMAL_STANDARD_DEVIATION, rel=0.1)


def test_xavier_normal_is_applied_to_matrices_and_normal_to_vectors() -> None:
    # Arrange
    xavier_std = (2.0 / (SIZE + SIZE)) ** 0.5

    # Act
    module = initialized(WeightInit.XAVIER_NORMAL)

    # Assert
    assert module.matrix.std().item() == pytest.approx(xavier_std, rel=0.1)
    assert module.vector.std().item() == pytest.approx(NORMAL_STANDARD_DEVIATION, rel=0.1)


@pytest.mark.parametrize("weight_init", list(WeightInit))
def test_same_seed_reproduces_and_different_seed_differs(weight_init: WeightInit) -> None:
    # Arrange / Act
    first, second, other = initialized(weight_init, 1), initialized(weight_init, 1), initialized(weight_init, 2)

    # Assert
    assert torch.equal(first.matrix, second.matrix)
    assert not torch.equal(first.matrix, other.matrix)
