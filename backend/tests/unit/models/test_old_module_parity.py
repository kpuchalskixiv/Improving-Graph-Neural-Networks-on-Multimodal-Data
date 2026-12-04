"""Numerical parity with the thesis modules `srgnn_model.SessionGraph` and `tagnn_model.TagnnSessionGraph`.

Removable together with the old flat modules once they are deleted.
"""

from types import SimpleNamespace

import pytest
import torch
from tests.unit.models.session_batches import HIDDEN_SIZE, ITEM_COUNT, build_batch

from session_recommendation.experiments.legacy_run_translation import THESIS_PARAMETER_TO_NEW
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.tagnn import TAGNN
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.session_graph.batch import SessionGraphBatch
from session_recommendation.srgnn_model import SessionGraph
from session_recommendation.tagnn_model import TagnnSessionGraph

NEW_TO_OLD_PARAMETER_NAMES = {new: old for old, new in THESIS_PARAMETER_TO_NEW.items()}


def old_options(hybrid: bool) -> SimpleNamespace:
    return SimpleNamespace(hiddenSize=HIDDEN_SIZE, batchSize=3, nonhybrid=not hybrid, step=2, weight_init="uniform")


def copy_weights_to_old(new_model: torch.nn.Module, old_model: torch.nn.Module) -> None:
    old_parameters = dict(old_model.named_parameters())
    for new_name, parameter in new_model.named_parameters():
        old_parameters[NEW_TO_OLD_PARAMETER_NAMES[new_name]].data.copy_(parameter.data)


def old_scores(old_model: SessionGraph | TagnnSessionGraph, batch: SessionGraphBatch) -> torch.Tensor:
    node_hidden = old_model(batch.items.to(torch.int32), batch.adjacency)
    click_hidden = torch.stack([node_hidden[row][batch.alias_indices[row]] for row in range(len(batch))])
    return old_model.compute_scores(click_hidden, batch.mask)


def make_config(hybrid: bool) -> RecommenderConfig:
    return RecommenderConfig(hidden_size=HIDDEN_SIZE, propagation_steps=2, hybrid=hybrid, weight_init=WeightInit.NORMAL)


@pytest.mark.parametrize("hybrid", [True, False])
def test_srgnn_scores_match_old_session_graph(hybrid: bool) -> None:
    # Arrange
    new_model = SRGNN(make_config(hybrid), ITEM_COUNT, generator=torch.Generator().manual_seed(3))
    old_model = SessionGraph(old_options(hybrid), ITEM_COUNT)
    copy_weights_to_old(new_model, old_model)
    batch = build_batch()

    # Act
    with torch.no_grad():
        new_result = new_model.score(batch)
        old_result = old_scores(old_model, batch)

    # Assert
    assert torch.equal(new_result, old_result)


@pytest.mark.parametrize("hybrid", [True, False])
def test_tagnn_scores_match_old_tagnn_session_graph(hybrid: bool) -> None:
    # Arrange
    new_model = TAGNN(make_config(hybrid), ITEM_COUNT, generator=torch.Generator().manual_seed(3))
    old_model = TagnnSessionGraph(old_options(hybrid), ITEM_COUNT)
    copy_weights_to_old(new_model, old_model)
    batch = build_batch()

    # Act
    with torch.no_grad():
        new_result = new_model.score(batch)
        old_result = old_scores(old_model, batch)

    # Assert
    assert torch.equal(new_result, old_result)
