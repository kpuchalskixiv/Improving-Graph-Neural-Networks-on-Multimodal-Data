import math
from enum import Enum

import torch
from torch import nn

NORMAL_STANDARD_DEVIATION = 0.1


class WeightInit(Enum):
    UNIFORM = "uniform"
    NORMAL = "normal"
    XAVIER_NORMAL = "xavier_normal"


def initialize_parameters(
    module: nn.Module, weight_init: WeightInit, hidden_size: int, generator: torch.Generator
) -> None:
    """Re-draw every parameter of `module` according to `weight_init`, using `generator`."""
    uniform_bound = 1.0 / math.sqrt(hidden_size)
    for parameter in module.parameters():
        match weight_init:
            case WeightInit.UNIFORM:
                nn.init.uniform_(parameter, -uniform_bound, uniform_bound, generator=generator)
            case WeightInit.NORMAL:
                nn.init.normal_(parameter, 0, NORMAL_STANDARD_DEVIATION, generator=generator)
            case WeightInit.XAVIER_NORMAL:
                if parameter.dim() < 2:
                    nn.init.normal_(parameter, 0, NORMAL_STANDARD_DEVIATION, generator=generator)
                else:
                    nn.init.xavier_normal_(parameter, generator=generator)
