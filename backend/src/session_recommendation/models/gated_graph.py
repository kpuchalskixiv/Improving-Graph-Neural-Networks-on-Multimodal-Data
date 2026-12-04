import torch
from torch import nn
from torch.nn import functional


class GatedGraphCell(nn.Module):
    """Gated graph neural network propagation (Li et al., 2016) over a session graph.

    `adjacency` is float [B, N, 2N], `[incoming | outgoing]`; `hidden` is float [B, N, H].
    """

    def __init__(self, hidden_size: int, propagation_steps: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.propagation_steps = propagation_steps
        gate_size = 3 * hidden_size
        self.input_gate_weight = nn.Parameter(torch.empty(gate_size, 2 * hidden_size))
        self.hidden_gate_weight = nn.Parameter(torch.empty(gate_size, hidden_size))
        self.input_gate_bias = nn.Parameter(torch.empty(gate_size))
        self.hidden_gate_bias = nn.Parameter(torch.empty(gate_size))
        self.incoming_bias = nn.Parameter(torch.empty(hidden_size))
        self.outgoing_bias = nn.Parameter(torch.empty(hidden_size))
        self.incoming_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.outgoing_projection = nn.Linear(hidden_size, hidden_size, bias=True)

    def propagate_once(self, adjacency: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        node_count = adjacency.shape[1]
        incoming = torch.matmul(adjacency[:, :, :node_count], self.incoming_projection(hidden)) + self.incoming_bias
        outgoing = (
            torch.matmul(adjacency[:, :, node_count : 2 * node_count], self.outgoing_projection(hidden))
            + self.outgoing_bias
        )
        gate_input = functional.linear(torch.cat([incoming, outgoing], 2), self.input_gate_weight, self.input_gate_bias)
        gate_hidden = functional.linear(hidden, self.hidden_gate_weight, self.hidden_gate_bias)
        input_reset, input_update, input_new = gate_input.chunk(3, 2)
        hidden_reset, hidden_update, hidden_new = gate_hidden.chunk(3, 2)
        reset_gate = torch.sigmoid(input_reset + hidden_reset)
        update_gate = torch.sigmoid(input_update + hidden_update)
        new_gate = torch.tanh(input_new + reset_gate * hidden_new)
        return new_gate + update_gate * (hidden - new_gate)

    def forward(self, adjacency: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        for _ in range(self.propagation_steps):
            hidden = self.propagate_once(adjacency, hidden)
        return hidden
