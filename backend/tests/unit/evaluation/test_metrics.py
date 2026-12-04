import torch

from session_recommendation.evaluation.metrics import hit_rate_at_k, mean_reciprocal_rank_at_k


def _reference(scores: torch.Tensor, targets: torch.Tensor, k: int) -> tuple[float, float]:
    top = scores.topk(k).indices
    hits, reciprocal = 0.0, 0.0
    for row, target in zip(top, targets, strict=True):
        positions = torch.where(row == target - 1)[0]
        if len(positions):
            hits += 1
            reciprocal += 1 / (positions[0].item() + 1)
    return 100 * hits / len(targets), 100 * reciprocal / len(targets)


def test_hit_and_mrr_on_hand_built_scores() -> None:
    # Arrange: 4 items (columns 0..3 are items 1..4)
    scores = torch.tensor(
        [
            [0.9, 0.5, 0.1, 0.2],
            [0.1, 0.2, 0.9, 0.5],
            [0.9, 0.8, 0.7, 0.1],
        ]
    )
    targets = torch.tensor([1, 4, 4])

    # Act
    hit = hit_rate_at_k(scores, targets, 2)
    mrr = mean_reciprocal_rank_at_k(scores, targets, 2)

    # Assert: ranks 1, 2, outside top-2
    assert abs(hit.item() - 200 / 3) < 1e-4
    assert abs(mrr.item() - 100 * (1 + 0.5 + 0) / 3) < 1e-4


def test_metrics_match_loop_on_random_scores() -> None:
    # Arrange
    generator = torch.Generator().manual_seed(0)
    scores = torch.randn(32, 50, generator=generator)
    targets = torch.randint(1, 51, (32,), generator=generator)

    # Act
    hit = hit_rate_at_k(scores, targets, 20)
    mrr = mean_reciprocal_rank_at_k(scores, targets, 20)

    # Assert
    expected_hit, expected_mrr = _reference(scores, targets, 20)
    assert abs(hit.item() - expected_hit) < 1e-4
    assert abs(mrr.item() - expected_mrr) < 1e-4
