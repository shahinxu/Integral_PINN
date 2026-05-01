import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Residual MLP block used in the time surrogate network.

    This block applies two linear layers with LayerNorm and GELU
    activations, and adds the input as a residual connection.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TimeResNet(nn.Module):
    """Time-conditioned ResNet surrogate x_phi(t).

    Maps scalar time inputs t to a vector-valued state x_phi(t), and
    supports optional normalization of both time and outputs.
    """

    def __init__(
        self,
        output_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Linear(1, hidden_dim)
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(max(0, num_layers - 2))]
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)

        # Normalization statistics for time and state.
        self.register_buffer("t_mean", torch.tensor(0.0))
        self.register_buffer("t_std", torch.tensor(1.0))
        self.register_buffer("x_mean", torch.zeros(output_dim))
        self.register_buffer("x_std", torch.ones(output_dim))

    def forward(self, t: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        """Evaluate the surrogate trajectory at times t.

        Args:
            t: 1D tensor of shape [T] containing time points.
            normalize: If True, apply stored normalization to t and
                de-normalize network outputs to the original state space.
        """
        if normalize:
            t = (t - self.t_mean) / (self.t_std + 1e-8)
        h = torch.tanh(self.input_layer(t.unsqueeze(-1)))
        for block in self.res_blocks:
            h = block(h)
        out = self.output_layer(h)
        if normalize:
            out = out * self.x_std + self.x_mean
        return out
