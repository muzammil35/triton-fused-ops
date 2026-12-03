# tests/test_reference.py
import pytest
import torch
import torch.nn.functional as F

from src.ops.reference import rms_norm_ref

EPS = 1e-6
SHAPES = [(1, 8), (3, 5), (1, 127), (17, 1029), (64, 4096)]

def make_inputs(shape, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=dtype)
    w = torch.randn(shape[1], dtype=dtype)
    return x, w

@pytest.mark.parametrize("shape", SHAPES)
def test_matches_torch(shape):
    x, w = make_inputs(shape)
    expected = F.rms_norm(x, (shape[1],), weight=w, eps=EPS)
    torch.testing.assert_close(rms_norm_ref(x, w, EPS), expected)

def test_rows_are_independent():
    x, w = make_inputs((16, 1029))
    before = rms_norm_ref(x, w, EPS)

    x_changed = x.clone()
    x_changed[3] = torch.randn(1029) * 100
    after = rms_norm_ref(x_changed, w, EPS)

    others = [i for i in range(16) if i != 3]
    torch.testing.assert_close(after[others], before[others], atol=0, rtol=0)
    assert not torch.allclose(after[3], before[3])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 8), (3, 5), (4, 3, 64)])
def test_preserves_shape_and_dtype(shape, dtype):
    x = torch.randn(shape).to(dtype)
    w = torch.randn(shape[-1]).to(dtype)
    y = rms_norm_ref(x, w, EPS)
    assert y.shape == x.shape
    assert y.dtype == dtype
