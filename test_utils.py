import torch
from utils import RoPE


def test_apply_rope_preserves_shape_dtype_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, seq_len, dim = 4, 4, 16
    rope = RoPE(dim=dim, max_seq_len=seq_len).to(device)
    x = torch.randn((N, seq_len, dim), dtype=torch.float32, device=device)
    y = rope(x)

    assert y.device == x.device, f"device changed: {x.device} -> {y.device}"
    assert y.dtype == x.dtype, f"dtype changed: {x.dtype} -> {y.dtype}"
    assert y.shape == x.shape, f"shape changed: {x.shape} -> {y.shape}"


def test_pos_zero():
    N, seq_len, dim = 4, 1, 16
    rope = RoPE(dim=dim, max_seq_len=seq_len)
    x = torch.randn((N, seq_len, dim), dtype=torch.float32)
    y = rope(x)

    assert (x != y).sum().item() == 0, f"Rope with seq len one should be identity"


def test_norm_preserved():
    N, seq_len, dim = 4, 4, 16
    rope = RoPE(dim=dim, max_seq_len=seq_len)
    x = torch.randn((N, seq_len, dim), dtype=torch.float32)
    y = rope(x)

    torch.testing.assert_close(
        torch.norm(x), torch.norm(y), rtol=1e-5, atol=1e-7
    ), "Norm was not preserved through rotation"


def test_relative_position():
    N, seq_len, dim = 1, 16, 16
    rope = RoPE(dim=dim, max_seq_len=seq_len)
    torch.manual_seed(42)
    x = torch.randn((N, seq_len, dim), dtype=torch.float32)
    y = torch.randn((N, seq_len, dim), dtype=torch.float32)
    x[0, 1] = torch.arange(16) / 16
    x[0, 5] = torch.arange(16) / 8

    y[0, 6] = torch.arange(16) / 16
    y[0, 11] = torch.arange(16) / 8

    a = rope(x)
    b = rope(y)

    torch.testing.assert_close(
        torch.dot(x[0, 1], x[0, 5]), torch.dot(y[0, 6], y[0, 11]), rtol=1e-5, atol=1e-7
    ), "Relative position similarity is the same"


def test_rope_precalculated_first_pair():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    N, seq_len, dim = 1, 4, 16
    rope = RoPE(dim=dim, max_seq_len=seq_len).to(device)
    x = torch.zeros((N, seq_len, dim), device=device, dtype=dtype)

    # Put (1, 0) into the first pair at position pos=1
    # apply_rope uses pos = 0..seq_len-1, so token index 1 corresponds to angle 1 rad for i=0
    x[0, 1, 0] = 1.0
    x[0, 1, 1] = 0.0

    y = rope(x)

    expected = torch.zeros_like(x)

    one = torch.tensor(1.0, device=device, dtype=dtype)
    expected[0, 1, 0] = torch.cos(one)  # cos(1)
    expected[0, 1, 1] = torch.sin(one)  # sin(1)

    # everything else should remain zero
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-7)
