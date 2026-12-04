"""Numerical parity with the thesis modules `srgnn_model.SessionGraph` and `tagnn_model.TagnnSessionGraph`.

Removable together with the old flat modules once they are deleted.
"""

from types import SimpleNamespace

import pytest
import torch
from tests.unit.models.session_batches import HIDDEN_SIZE, ITEM_COUNT, build_batch

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.tagnn import TAGNN
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.session_graph.batch import SessionGraphBatch
from session_recommendation.srgnn_model import SessionGraph
from session_recommendation.tagnn_model import TagnnSessionGraph

NEW_TO_OLD_PARAMETER_NAMES = {
    "item_embedding.weight": "embedding.weight",
    "graph_cell.input_gate_weight": "gnn.w_ih",
    "graph_cell.hidden_gate_weight": "gnn.w_hh",
    "graph_cell.input_gate_bias": "gnn.b_ih",
    "graph_cell.hidden_gate_bias": "gnn.b_hh",
    "graph_cell.incoming_bias": "gnn.b_iah",
    "graph_cell.outgoing_bias": "gnn.b_oah",
    "graph_cell.incoming_projection.weight": "gnn.linear_edge_in.weight",
    "graph_cell.incoming_projection.bias": "gnn.linear_edge_in.bias",
    "graph_cell.outgoing_projection.weight": "gnn.linear_edge_out.weight",
    "graph_cell.outgoing_projection.bias": "gnn.linear_edge_out.bias",
    "readout.last_click_projection.weight": "linear_one.weight",
    "readout.last_click_projection.bias": "linear_one.bias",
    "readout.click_projection.weight": "linear_two.weight",
    "readout.click_projection.bias": "linear_two.bias",
    "readout.attention_logit.weight": "linear_three.weight",
    "hybrid_transform.weight": "linear_transform.weight",
    "hybrid_transform.bias": "linear_transform.bias",
    "target_projection.weight": "linear_t.weight",
}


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
