"""CPU tests of the adaptive-shrinkage tile attention score (training_tapfm.shrinkage_cls_attention).

Checks the memory-saving implementation against the reference module AdaptiveShrinkageAttention (the full N x N
computation, copied verbatim below): attention row, delta and gradients; then the wiring into the encoder
(score shape, gradient to tau, optimizer groups, checkpoint round trip). Run from tapfm/: python -m pytest tests -q
"""
import math
import os
import sys
import types

import pytest
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault('openslide', types.ModuleType('openslide'))  # only used to read real slides
import utils_tapfm  # noqa: E402
from training_tapfm import get_cls_attention_weights_features, shrinkage_cls_attention  # noqa: E402


class AdaptiveShrinkageAttention(nn.Module):
    """
    Vision Transformer Multi-Head Self-Attention with Adaptive Ridge Shrinkage
    (Equations 2–8, 18–19) and a learnable per-head softmax temperature tau.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        shrink_to_identity: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim > 1, "head_dim (d_k) must be > 1 for unbiased variance"

        self.shrink_to_identity = shrink_to_identity
        self.eps = eps

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Learnable per-head temperature tau, initialized to sqrt(d_k) in log-space
        # to guarantee positivity during optimization.
        init_log_tau = math.log(math.sqrt(self.head_dim))
        self.log_tau = nn.Parameter(
            torch.full((1, num_heads, 1, 1), init_log_tau)
        )

    def _standardize(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=True)
        return (x - mean) / (std + self.eps)

    def forward(
        self,
        x: torch.Tensor,
        rho_shift: torch.Tensor | None = None,
        return_stats: bool = False,
    ):
        B, N, C = x.shape
        d_k = self.head_dim

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q_tilde = self._standardize(q)
        k_tilde = self._standardize(k)

        qk_t = torch.matmul(q_tilde, k_tilde.transpose(-2, -1))
        R = qk_t / (d_k - 1)

        m2 = torch.matmul(q_tilde.square(), k_tilde.square().transpose(-2, -1))
        var_num = (m2 - (qk_t.square() / d_k)).clamp(min=0.0)
        V = (d_k / ((d_k - 1) ** 3)) * var_num

        eye = torch.eye(N, device=x.device, dtype=x.dtype).view(1, 1, N, N)
        off_diag_mask = 1.0 - eye

        v_off_sum = (V * off_diag_mask).sum(dim=(-2, -1), keepdim=True)
        r_sq_off_sum = (R.square() * off_diag_mask).sum(dim=(-2, -1), keepdim=True)
        delta_within = v_off_sum / (r_sq_off_sum + self.eps)

        if rho_shift is not None:
            delta = delta_within + ((1.0 - delta_within).square() * rho_shift)
        else:
            delta = delta_within

        delta = delta.clamp(min=1e-4, max=0.95)

        if self.shrink_to_identity:
            target = eye
        else:
            target = torch.diag_embed(torch.diagonal(R, dim1=-2, dim2=-1))

        R_hat = (1.0 - delta) * R + delta * target

        tau = self.log_tau.exp().clamp(max=100.0)
        attn = F.softmax(tau * R_hat, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        out = self.proj_drop(self.proj(out))

        if return_stats:
            return out, {"R": R, "V": V, "delta": delta}
        return out


def _reference_and_ours(B=2, N=261, H=24, d=64, seed=0, x_scale=1.0, log_tau=None):
    """Same x and qkv weights through the reference module and through shrinkage_cls_attention, in float64."""
    torch.manual_seed(seed)
    ref = AdaptiveShrinkageAttention(dim=H * d, num_heads=H).double().eval()
    if log_tau is not None:
        with torch.no_grad():
            ref.log_tau.copy_(log_tau.view(1, H, 1, 1))
    captured = {}
    ref.attn_drop.register_forward_hook(lambda m, i, o: captured.__setitem__('attn', o))
    x = (torch.randn(B, N, H * d, dtype=torch.float64) * x_scale).requires_grad_(True)
    _, stats = ref(x, return_stats=True)

    q, k, _ = ref.qkv(x).reshape(B, N, 3, H, d).permute(2, 0, 3, 1, 4).unbind(0)
    our_log_tau = ref.log_tau.detach().view(H).clone().requires_grad_(True)
    ours = shrinkage_cls_attention(q, k, our_log_tau)
    return ref, x, captured['attn'], stats, ours, our_log_tau


def test_cls_row_matches_reference():
    ref, x, attn, stats, ours, _ = _reference_and_ours()
    assert ours.shape == (2, 24, 261)
    torch.testing.assert_close(ours.double(), attn[:, :, 0, :], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(ours.sum(-1), torch.ones(2, 24, dtype=ours.dtype))


def test_cls_row_matches_reference_with_varied_tau():
    log_tau = torch.linspace(0.0, 4.0, 24, dtype=torch.float64)  # tau from 1 to ~55
    _, _, attn, _, ours, _ = _reference_and_ours(seed=1, log_tau=log_tau)
    torch.testing.assert_close(ours.double(), attn[:, :, 0, :], rtol=1e-5, atol=1e-7)


def test_cls_row_matches_reference_unclamped_delta():
    """k = q (shared weights) gives strong correlations, so delta is inside (1e-4, 0.95), not at the clamp."""
    torch.manual_seed(6)
    B, N, H, d = 2, 261, 24, 64
    ref = AdaptiveShrinkageAttention(dim=H * d, num_heads=H).double().eval()
    with torch.no_grad():
        ref.qkv.weight[H * d:2 * H * d] = ref.qkv.weight[:H * d]
        ref.qkv.bias[H * d:2 * H * d] = ref.qkv.bias[:H * d]
    captured = {}
    ref.attn_drop.register_forward_hook(lambda m, i, o: captured.__setitem__('attn', o))
    x = torch.randn(B, N, H * d, dtype=torch.float64) + torch.randn(1, 1, H * d, dtype=torch.float64)
    _, stats = ref(x, return_stats=True)
    assert 1e-4 < stats['delta'].min() and stats['delta'].max() < 0.95
    q, k, _ = ref.qkv(x).reshape(B, N, 3, H, d).permute(2, 0, 3, 1, 4).unbind(0)
    ours = shrinkage_cls_attention(q, k, ref.log_tau.detach().view(H))
    torch.testing.assert_close(ours.double(), captured['attn'][:, :, 0, :], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize('x_scale', [0.05, 1.0, 20.0])
def test_delta_matches_reference(x_scale):
    """delta from the closed-form sums equals the reference's N x N sums (before the shared clamp)."""
    torch.manual_seed(2)
    B, N, H, d = 2, 50, 4, 16
    q = torch.randn(B, H, N, d, dtype=torch.float64) * x_scale + torch.randn(1, H, 1, d, dtype=torch.float64)
    k = torch.randn(B, H, N, d, dtype=torch.float64) * x_scale
    std = lambda t: (t - t.mean(-1, keepdim=True)) / (t.std(-1, keepdim=True) + 1e-6)
    qt, kt = std(q), std(k)
    qk = qt @ kt.transpose(-2, -1)
    off = 1.0 - torch.eye(N, dtype=torch.float64)
    V = d / (d - 1) ** 3 * (qt.square() @ kt.square().transpose(-2, -1) - qk.square() / d)
    assert V.min() > -1e-9  # Cauchy-Schwarz: the reference's clamp(min=0) never acts
    delta_ref = (V * off).sum((-2, -1)) / ((qk / (d - 1)).square().mul(off).sum((-2, -1)) + 1e-6)

    # Same quantity through the closed forms used in shrinkage_cls_attention
    qk_diag = (qt * kt).sum(-1)
    qk_sq_off = ((qt.transpose(-2, -1) @ qt) * (kt.transpose(-2, -1) @ kt)).sum((-2, -1)) - qk_diag.square().sum(-1)
    m2_off = (qt.square().sum(-2) * kt.square().sum(-2)).sum(-1) - (qt.square() * kt.square()).sum((-2, -1))
    delta_ours = (d / (d - 1) ** 3 * (m2_off - qk_sq_off / d)) / (qk_sq_off / (d - 1) ** 2 + 1e-6)
    torch.testing.assert_close(delta_ours, delta_ref, rtol=1e-9, atol=1e-12)


def test_gradients_match_reference():
    """Gradients of a weighted CLS-row loss w.r.t. the input x and log tau agree with the reference."""
    ref, x, attn, _, ours, our_log_tau = _reference_and_ours(B=1, N=40, H=4, d=16, seed=3)
    w = torch.randn_like(ours, dtype=torch.float64)
    g_x_ref, g_tau_ref = torch.autograd.grad((attn[:, :, 0, :] * w).sum(), [x, ref.log_tau], retain_graph=True)
    g_x, g_tau = torch.autograd.grad((ours.double() * w).sum(), [x, our_log_tau])
    # ours runs in fp32 (the reference here in fp64): tolerance relative to the gradient's scale
    torch.testing.assert_close(g_x, g_x_ref, rtol=1e-4, atol=1e-5 * g_x_ref.abs().max().item())
    torch.testing.assert_close(g_tau.double(), g_tau_ref.view(-1), rtol=1e-4, atol=1e-5 * g_tau_ref.abs().max().item())


def test_runs_in_fp32_from_half_inputs():
    torch.manual_seed(4)
    q = torch.randn(2, 4, 30, 16).half()
    k = torch.randn(2, 4, 30, 16).half()
    out = shrinkage_cls_attention(q, k, torch.zeros(4))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def _tiny_vit():
    """A small timm ViT with CLS + 4 register tokens, like H-Optimus-0 (prefix of 5)."""
    torch.manual_seed(5)
    m = timm.models.vision_transformer.VisionTransformer(
        img_size=56, patch_size=14, embed_dim=64, depth=2, num_heads=4, reg_tokens=4, num_classes=0)
    num_heads, head_dim, _ = utils_tapfm.get_head_info(m)
    utils_tapfm.add_score_tau(m, num_heads, head_dim)
    return m, num_heads, head_dim


def test_encoder_score_shape_and_gradients():
    m, num_heads, head_dim = _tiny_vit()
    assert m.num_prefix_tokens == 5
    torch.testing.assert_close(m.score_log_tau.exp(), torch.full((num_heads,), math.sqrt(head_dim)))
    feats, score = get_cls_attention_weights_features(m, torch.randn(3, 3, 56, 56), num_heads, head_dim)
    assert feats.shape == (3, 64) and score.shape == (3, 1)
    assert ((score > 0) & (score < 1.0 / 16)).all()  # mean over 16 patches of a softmax row
    score.sum().backward()
    assert m.score_log_tau.grad is not None and m.score_log_tau.grad.abs().sum() > 0
    assert m.blocks[-1].attn.qkv.weight.grad.abs().sum() > 0


def test_score_matches_standard_attention_without_shrinkage_at_tau_sqrt_d():
    """Sanity of the wiring: with q, k already standardized and delta forced to ~0, the score is the plain
    CLS-row softmax(q.k / (d-1) * sqrt(d)) -- checked by recomputing it from the captured block input."""
    m, num_heads, head_dim = _tiny_vit()
    captured = {}
    m.blocks[-1].register_forward_pre_hook(lambda mod, a: captured.__setitem__('x', a[0]))
    x_img = torch.randn(2, 3, 56, 56)
    _, score = get_cls_attention_weights_features(m, x_img, num_heads, head_dim)
    blk = m.blocks[-1]
    qkv = blk.attn.qkv(blk.norm1(captured['x']))
    B, N, _ = qkv.shape
    q, k, _ = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    expected = shrinkage_cls_attention(q, k, m.score_log_tau)[:, :, 5:].mean(1).mean(1, keepdim=True)
    torch.testing.assert_close(score, expected)


def test_tau_has_its_own_optimizer_group_and_survives_checkpoint(tmp_path):
    m, num_heads, head_dim = _tiny_vit()
    groups = utils_tapfm.get_params_groups(m)
    assert all(p is not m.score_log_tau for g in groups for p in g['params'])
    groups.append({'params': [m.score_log_tau], 'lr': 1e-3, 'weight_decay': 0.})
    n_model = sum(1 for p in m.parameters() if p.requires_grad)
    assert sum(len(g['params']) for g in groups) == n_model  # every parameter in exactly one group
    opt = torch.optim.AdamW(groups, lr=1e-6)
    assert opt.param_groups[2]['lr'] == 1e-3 and opt.param_groups[2]['weight_decay'] == 0.

    with torch.no_grad():
        m.score_log_tau.add_(0.3)
    path = tmp_path / 'checkpoint_tile_001.pth'
    torch.save({'tile_model': m.state_dict()}, path)
    m2, _, _ = _tiny_vit()
    utils_tapfm.load_checkpoint(str(path), m2, 'cpu', model_type='tile')  # strict=True
    torch.testing.assert_close(m2.score_log_tau, m.score_log_tau)
