import torch


def _top_k_hits(scores: torch.Tensor, targets: torch.Tensor, k: int) -> torch.Tensor:
    """Bool [B, k], True where the ranked item is the target; targets are 1-based item ids."""
    top_columns = scores.topk(k).indices
    return top_columns == (targets - 1).unsqueeze(1)


def hit_rate_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> torch.Tensor:
    """Percentage of sessions whose target is among the k best-scored items."""
    return 100 * _top_k_hits(scores, targets, k).any(dim=1).float().mean()


def mean_reciprocal_rank_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of 1 / rank of the target in percent, counting 0 when it is outside the top k."""
    hits = _top_k_hits(scores, targets, k)
    ranks = torch.arange(1, k + 1, device=scores.device)
    return 100 * (hits.float() / ranks).sum(dim=1).mean()
