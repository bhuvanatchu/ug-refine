"""Minimal pure-PyTorch stand-in for torch_scatter (only what AnySplat uses: dim=0, 1-D index)."""
import torch


def _size(index, dim_size):
    return int(index.max().item()) + 1 if dim_size is None else dim_size


def scatter_add(src, index, dim=0, out=None, dim_size=None):
    assert dim == 0 and index.dim() == 1
    n = _size(index, dim_size)
    res = torch.zeros((n,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    res.index_add_(0, index.long(), src)
    return res if out is None else out.add_(res)


def scatter_max(src, index, dim=0, out=None, dim_size=None):
    assert dim == 0 and index.dim() == 1
    n = _size(index, dim_size)
    idx = index.long().view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    res = torch.full((n,) + tuple(src.shape[1:]), float("-inf"), dtype=src.dtype, device=src.device)
    res = res.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    return res, torch.zeros_like(res, dtype=torch.long)


def scatter_mean(src, index, dim=0, out=None, dim_size=None):
    s = scatter_add(src, index, dim, None, dim_size)
    c = scatter_add(torch.ones_like(src), index, dim, None, dim_size).clamp(min=1)
    return s / c
