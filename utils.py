import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from jaxtyping import Float


class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int) -> None:
        super().__init__()
        assert dim % 2 == 0, "dim must be divisible by 2."
        self.dim = dim

        idx: Float[Tensor, "dim"] = torch.arange(dim // 2).to(dtype=torch.float32)
        pos: Float[Tensor, "seq_len 1"] = (
            torch.arange(max_seq_len).unsqueeze(-1).to(dtype=torch.float32)
        )
        thetas: Float[Tensor, "dim 1"] = torch.pow(10000, (-2 * idx) / dim).unsqueeze(
            -1
        )

        coss: Float[Tensor, "1 seq_len dim"] = (
            torch.cos(thetas @ pos.T)
            .transpose_(-1, -2)
            .repeat_interleave(2, dim=-1)
            .unsqueeze(0)
        )
        sinn: Float[Tensor, "1 seq_len dim"] = (
            torch.sin(thetas @ pos.T)
            .transpose_(-1, -2)
            .repeat_interleave(2, dim=-1)
            .unsqueeze(0)
        )
        sign_flip = torch.tensor((-1.0, 1.0))

        self.register_buffer("sinn", sinn, persistent=False)
        self.register_buffer("coss", coss, persistent=False)
        self.register_buffer("sign_flip", sign_flip, persistent=False)

    def forward(self, x: Float[Tensor, "N seq_len dim"]) -> Tensor:
        """
        Function applies RoPE embeddings to input vectors.

        Args:
            x: Input tensor of shape (N, seq_len, dim)
        Returns:
            Tensor with RoPE applied, of shape (N, seq_len, dim)
        """
        assert x.dim() == 3, "Input tensor must be of shape (N, seq_len, dim)"

        N, seq_len, dim = x.shape

        assert self.dim == dim, "input does not match set dim"

        alt_x: Float[Tensor, "N*seq_len*dim 2"] = (
            x.view(-1, 2).flip(dims=[-1]) * self.sign_flip  # pyrefly:ignore
        )
        alt_x: Float[Tensor, "N seq_len dim"] = alt_x.view((N, seq_len, dim))

        return (
            x * self.coss[:, :seq_len, :]  # pyrefly:ignore
            + alt_x * self.sinn[:, :seq_len, :]  # pyrefly:ignore
        )
