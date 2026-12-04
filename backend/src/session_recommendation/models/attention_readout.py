import torch
from torch import nn
from torch.nn import functional


class AttentionReadout(nn.Module):
    """Soft-attention pooling of per-click hidden states into one vector per session (SR-GNN).

    `click_hidden` is float [B, L, H] and `mask` bool [B, L]. The attention is
    anchored on the last real click. With `softmax_attention` the weights are
    softmax-normalised over the sequence (TAGNN) instead of raw logits (SR-GNN).
    Any hybrid transform with the last click is applied by the caller.
    """

    def __init__(self, hidden_size: int, softmax_attention: bool = False) -> None:
        super().__init__()
        self.softmax_attention = softmax_attention
        self.last_click_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.click_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.attention_logit = nn.Linear(hidden_size, 1, bias=False)

    @staticmethod
    def last_click_hidden(click_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        last_positions = mask.sum(1) - 1
        return click_hidden[torch.arange(mask.shape[0], device=click_hidden.device), last_positions]

    def attend(self, click_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The attention-weighted sum of the real clicks, float [B, H]."""
        last_click = self.last_click_hidden(click_hidden, mask)
        query = self.last_click_projection(last_click).unsqueeze(1)
        logits = self.attention_logit(torch.sigmoid(query + self.click_projection(click_hidden)))
        weights = functional.softmax(logits, 1) if self.softmax_attention else logits
        return torch.sum(weights * click_hidden * mask.unsqueeze(-1).to(click_hidden.dtype), 1)
