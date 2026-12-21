import types
import torch.nn.functional as F


def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None, op=None, **kw):
    """xformers layout [B, M, H, K] -> SDPA layout [B, H, M, K] and back."""
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    kwargs = {"attn_mask": attn_bias, "dropout_p": p}
    if scale is not None:
        kwargs["scale"] = scale
    return F.scaled_dot_product_attention(q, k, v, **kwargs).transpose(1, 2)


class _Op:  # placeholders so `op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp)` still parses
    pass


fmha = types.SimpleNamespace(flash=types.SimpleNamespace(FwOp=_Op, BwOp=_Op),
                             cutlass=types.SimpleNamespace(FwOp=_Op, BwOp=_Op))
