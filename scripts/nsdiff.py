from dataclasses import dataclass
import argparse
import inspect
import sys

import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from opensora.schedulers.rf import fix_guidance_flaw, get_oscillation_gs
from opensora.schedulers.rf.time_sampler import timestep_transform


def _diff_x(x):
    return F.pad(x[..., 1:] - x[..., :-1], (0, 1, 0, 0, 0, 0))


def _diff_y(x):
    return F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1, 0, 0))


def _laplacian(x):
    x_pad = F.pad(x, (1, 1, 1, 1, 0, 0), mode="replicate")
    center = x_pad[..., 1:-1, 1:-1]
    left = x_pad[..., 1:-1, :-2]
    right = x_pad[..., 1:-1, 2:]
    up = x_pad[..., :-2, 1:-1]
    down = x_pad[..., 2:, 1:-1]
    return left + right + up + down - 4.0 * center


def _temporal_smooth(x, kernel_size):
    if x.size(2) < 3 or kernel_size <= 1:
        return x
    kernel_size = min(kernel_size, x.size(2))
    if kernel_size % 2 == 0:
        kernel_size -= 1
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    x_pad = F.pad(x, (0, 0, 0, 0, pad, pad), mode="replicate")
    return F.avg_pool3d(x_pad, kernel_size=(kernel_size, 1, 1), stride=1)


def _soft_adaptive_mask(score, threshold):
    reduce_dims = tuple(range(1, score.dim()))
    mean = score.mean(dim=reduce_dims, keepdim=True)
    std = score.std(dim=reduce_dims, keepdim=True).clamp_min(1e-6)
    center = mean + threshold * std
    width = (0.5 * std).clamp_min(1e-6)
    return torch.sigmoid((score - center) / width)


def _smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class NSDiffGuidanceConfig:
    enabled: bool = False
    detector: str = "latent"
    strength: float = 0.15
    start_ratio: float = 0.25
    end_ratio: float = 1.0
    update_interval: int = 4
    temporal_kernel: int = 5
    rgb_decode_interval: int = 4
    rgb_max_size: int = 96
    rgb_edge_weight: float = 0.5
    motion_threshold: float = 0.25
    fluid_threshold: float = 0.75
    rigid_weight: float = 1.0
    fluid_weight: float = 1.0
    viscosity: float = 0.05
    pressure_weight: float = 0.01
    advection_weight: float = 0.5
    max_delta_ratio: float = 0.15
    pcli: bool = False
    pcli_hidden_size: int = 128
    pcli_num_heads: int = 4
    pcli_token_t: int = 4
    pcli_token_h: int = 8
    pcli_token_w: int = 8
    pcli_text_dim: int = 0
    pcli_scale: float = 0.05
    pcli_init_scale: float = 0.0
    pcli_ckpt: str = ""
    pcli_policy_hidden_size: int = 256
    pcli_policy_max_scale: float = 0.5
    pcli_policy_bias_scale: float = 0.05
    pcli_debug: bool = False


class NSDiffPCLIAdapter(nn.Module):
    def __init__(
        self,
        latent_channels,
        physics_channels=7,
        hidden_size=128,
        num_heads=4,
        token_grid=(4, 8, 8),
        text_dim=0,
        init_scale=0.0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("pcli_hidden_size must be divisible by pcli_num_heads")
        self.latent_channels = latent_channels
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.token_grid = token_grid
        self.text_dim = int(text_dim or 0)

        self.physics_encoder = nn.Sequential(
            nn.Conv3d(physics_channels, hidden_size, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv3d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.q_proj = nn.Linear(latent_channels, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, latent_channels)
        self.gate = nn.Parameter(torch.tensor(float(init_scale)))
        if self.text_dim > 0:
            self.text_proj = nn.Sequential(
                nn.LayerNorm(self.text_dim),
                nn.Linear(self.text_dim, hidden_size * 2),
            )
        else:
            self.text_proj = None

    def _pool_size(self, x):
        _, _, t, h, w = x.shape
        return (
            max(1, min(int(self.token_grid[0]), t)),
            max(1, min(int(self.token_grid[1]), h)),
            max(1, min(int(self.token_grid[2]), w)),
        )

    def _to_tokens(self, x):
        b, c, t, h, w = x.shape
        return x.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c)

    def _from_tokens(self, tokens, shape):
        b, t, h, w, c = shape
        return tokens.reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, z, physics_fields, text_cond=None, text_mask=None):
        dtype = z.dtype
        module_dtype = self.gate.dtype
        target_size = z.shape[2:]
        pool_size = self._pool_size(z)

        z_low = F.adaptive_avg_pool3d(z.to(module_dtype), pool_size)
        physics_low = F.adaptive_avg_pool3d(physics_fields.to(module_dtype), pool_size)
        physics_low = self.physics_encoder(physics_low)
        if self.text_proj is not None and text_cond is not None:
            text_feat = _pool_text_condition(text_cond, text_mask, z.shape[0]).to(device=z.device, dtype=module_dtype)
            text_scale, text_shift = self.text_proj(text_feat).chunk(2, dim=-1)
            text_scale = text_scale[:, :, None, None, None]
            text_shift = text_shift[:, :, None, None, None]
            physics_low = physics_low * (1.0 + 0.1 * torch.tanh(text_scale)) + 0.1 * torch.tanh(text_shift)

        b, _, t, h, w = z_low.shape
        q = self.q_proj(self._to_tokens(z_low))
        k = self.k_proj(self._to_tokens(physics_low))
        v = self.v_proj(self._to_tokens(physics_low))

        q = q.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t * h * w, self.hidden_size)
        out = self.out_proj(out)
        out = self._from_tokens(out, (b, t, h, w, self.latent_channels))
        out = F.interpolate(out, size=target_size, mode="trilinear", align_corners=False)
        return (torch.tanh(self.gate) * out).to(dtype)


class NSDiffPCLIPolicyHead(nn.Module):
    def __init__(self, feature_dim, latent_channels, hidden_size=256, max_scale=0.5, bias_scale=0.05):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.max_scale = max_scale
        self.bias_scale = bias_scale
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, latent_channels * 2),
        )

    def forward(self, features, pcli_residual, physics_corr):
        scale, bias = self.net(features).chunk(2, dim=-1)
        scale = torch.tanh(scale) * self.max_scale
        bias = torch.tanh(bias) * self.bias_scale
        scale = scale[:, :, None, None, None]
        bias = bias[:, :, None, None, None]
        return pcli_residual + scale * physics_corr + bias


def _pcli_state_features(z, physics_fields, physics_corr):
    reduce_dims = tuple(range(2, z.dim()))
    z_mean = z.float().mean(dim=reduce_dims)
    z_std = z.float().std(dim=reduce_dims).clamp_min(1e-6)
    phys_mean = physics_fields.float().mean(dim=reduce_dims)
    phys_std = physics_fields.float().std(dim=reduce_dims).clamp_min(1e-6)
    corr_mean = physics_corr.float().mean(dim=reduce_dims)
    corr_std = physics_corr.float().std(dim=reduce_dims).clamp_min(1e-6)
    return torch.cat([z_mean, z_std, phys_mean, phys_std, corr_mean, corr_std], dim=-1)


def _pool_text_condition(text_cond, text_mask=None, batch_size=None):
    if text_cond is None:
        return None
    y = text_cond
    if y.dim() == 4:
        y = y.squeeze(1)
    if y.dim() == 2:
        y = y[:, None, :]
    if batch_size is not None and y.shape[0] != batch_size:
        if y.shape[0] > batch_size:
            y = y[:batch_size]
            if text_mask is not None:
                text_mask = text_mask[:batch_size]
        elif y.shape[0] == 1:
            y = y.expand(batch_size, *y.shape[1:])
            if text_mask is not None:
                text_mask = text_mask.expand(batch_size, *text_mask.shape[1:])
        else:
            raise ValueError(f"text condition batch {y.shape[0]} does not match latent batch {batch_size}")
    if text_mask is None:
        return y.float().mean(dim=1)
    mask = text_mask
    if mask.dim() > 2:
        mask = mask.squeeze(1)
    mask = mask.to(device=y.device, dtype=y.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (y * mask[..., None]).float().sum(dim=1) / denom.float()


class NSDiffLatentGuidance:
    """Inference-time latent physics guidance for NS-Diff."""

    def __init__(self, config, vae=None, logger=None):
        if isinstance(config, dict):
            config = NSDiffGuidanceConfig(**config)
        self.config = config
        self.vae = vae
        self.logger = logger
        self.pcli_adapter = None
        self.pcli_policy_head = None
        self._pcli_policy_checked = False
        self._pcli_checkpoint = None
        self._text_cond = None
        self._text_mask = None
        self._rgb_cache = None
        self._warned_rgb_fallback = False
        self._last_pcli_norm = None

    @property
    def enabled(self):
        return self.config.enabled

    def attach_vae(self, vae):
        self.vae = vae
        self._rgb_cache = None
        return self

    def set_text_condition(self, text_cond=None, text_mask=None):
        self._text_cond = text_cond
        self._text_mask = text_mask
        return self

    def _activation_weight(self, step_index, total_steps, device):
        if total_steps <= 1:
            return torch.tensor(1.0, device=device)

        progress = step_index / max(total_steps - 1, 1)
        if progress < self.config.start_ratio or progress > self.config.end_ratio:
            return torch.tensor(0.0, device=device)

        span = max(self.config.end_ratio - self.config.start_ratio, 1e-6)
        local = (progress - self.config.start_ratio) / span
        return torch.tensor(float(_smoothstep(torch.tensor(local))), device=device)

    def _resize_field(self, field, size, mode="trilinear"):
        if tuple(field.shape[2:]) == tuple(size):
            return field
        if mode == "nearest":
            return F.interpolate(field.float(), size=size, mode=mode).to(field.dtype)
        return F.interpolate(field.float(), size=size, mode=mode, align_corners=False).to(field.dtype)

    def _estimate_regions_from_field(self, field):
        dt = F.pad(field[:, :, 1:] - field[:, :, :-1], (0, 0, 0, 0, 0, 1))
        motion = dt.square().mean(dim=1, keepdim=True).sqrt()
        motion_mask = _soft_adaptive_mask(motion, self.config.motion_threshold)

        grad_x = _diff_x(field)
        grad_y = _diff_y(field)
        proxy_u = (dt * grad_x).mean(dim=1, keepdim=True)
        proxy_v = (dt * grad_y).mean(dim=1, keepdim=True)
        proxy_u = _temporal_smooth(proxy_u, self.config.temporal_kernel)
        proxy_v = _temporal_smooth(proxy_v, self.config.temporal_kernel)

        div = _diff_x(proxy_u) + _diff_y(proxy_v)
        curl = _diff_x(proxy_v) - _diff_y(proxy_u)
        fluid_score = div.square() + curl.square()
        fluid_mask = _soft_adaptive_mask(fluid_score, self.config.fluid_threshold) * motion_mask
        rigid_mask = motion_mask * (1.0 - fluid_mask)
        return rigid_mask, fluid_mask, div, proxy_u, proxy_v

    def _estimate_regions_latent(self, x):
        return self._estimate_regions_from_field(x)

    def _decode_rgb_proxy(self, x, step_index):
        if self.vae is None:
            return None
        decode_interval = max(int(self.config.rgb_decode_interval), 1)
        if self._rgb_cache is not None and step_index % decode_interval != 0:
            cached_step, cached_shape, cached_proxy = self._rgb_cache
            if cached_shape == tuple(x.shape):
                return cached_proxy

        try:
            with torch.no_grad():
                vae_dtype = next(self.vae.parameters()).dtype
                proxy = self.vae.decode(x.detach().to(vae_dtype)).float()
        except Exception as exc:
            if self.logger is not None and not self._warned_rgb_fallback:
                self.logger.warning("NS-Diff RGB detector fallback to latent detector: %s", exc)
            self._warned_rgb_fallback = True
            return None

        if proxy.dim() != 5:
            return None

        max_size = int(self.config.rgb_max_size)
        if max_size > 0:
            _, _, t, h, w = proxy.shape
            scale = min(1.0, max_size / max(h, w))
            if scale < 1.0:
                size = (t, max(1, int(round(h * scale))), max(1, int(round(w * scale))))
                proxy = F.interpolate(proxy, size=size, mode="trilinear", align_corners=False)

        self._rgb_cache = (step_index, tuple(x.shape), proxy.detach())
        return self._rgb_cache[2]

    def _estimate_regions_rgb(self, x, step_index):
        proxy = self._decode_rgb_proxy(x, step_index)
        if proxy is None:
            return None

        rigid_mask, fluid_mask, div, proxy_u, proxy_v = self._estimate_regions_from_field(proxy)
        if self.config.rgb_edge_weight > 0:
            edge = (_diff_x(proxy).square() + _diff_y(proxy).square()).mean(dim=1, keepdim=True).sqrt()
            edge = _soft_adaptive_mask(edge, self.config.motion_threshold)
            edge_boost = 1.0 + self.config.rgb_edge_weight * edge
            rigid_mask = (rigid_mask * edge_boost).clamp(max=1.0)
            fluid_mask = (fluid_mask * edge_boost).clamp(max=1.0)

        target_size = x.shape[2:]
        rigid_mask = self._resize_field(rigid_mask, target_size)
        fluid_mask = self._resize_field(fluid_mask, target_size)
        div = self._resize_field(div, target_size)
        proxy_u = self._resize_field(proxy_u, target_size)
        proxy_v = self._resize_field(proxy_v, target_size)
        return rigid_mask, fluid_mask, div, proxy_u, proxy_v

    def _estimate_regions(self, x, step_index):
        detector = self.config.detector.lower()
        if detector not in {"latent", "rgb", "hybrid"}:
            raise ValueError(f"Unknown NS-Diff detector: {self.config.detector}")

        latent_regions = None
        if detector in {"latent", "hybrid"}:
            latent_regions = self._estimate_regions_latent(x)

        if detector in {"rgb", "hybrid"}:
            rgb_regions = self._estimate_regions_rgb(x, step_index)
            if rgb_regions is not None:
                if detector == "rgb" or latent_regions is None:
                    return rgb_regions
                return tuple((rgb + latent) * 0.5 for rgb, latent in zip(rgb_regions, latent_regions))

        if latent_regions is None:
            latent_regions = self._estimate_regions_latent(x)
        return latent_regions

    def _physics_correction(self, x, step_index):
        rigid_mask, fluid_mask, div, proxy_u, proxy_v = self._estimate_regions(x, step_index)

        rigid_target = _temporal_smooth(x, self.config.temporal_kernel)
        rigid_corr = rigid_target - x

        pressure_corr = -(_diff_x(div) + _diff_y(div))
        viscous_corr = _laplacian(x)
        advection_corr = proxy_u * _diff_x(x) + proxy_v * _diff_y(x)
        fluid_corr = (
            self.config.pressure_weight * pressure_corr
            + self.config.viscosity * viscous_corr
            - self.config.advection_weight * advection_corr
        )

        corr = self.config.rigid_weight * rigid_mask * rigid_corr
        corr = corr + self.config.fluid_weight * fluid_mask * fluid_corr
        return corr

    def _physics_fields(self, x, step_index):
        rigid_mask, fluid_mask, div, proxy_u, proxy_v = self._estimate_regions(x, step_index)
        motion = F.pad(x[:, :, 1:] - x[:, :, :-1], (0, 0, 0, 0, 0, 1)).square().mean(dim=1, keepdim=True).sqrt()
        curl = _diff_x(proxy_v) - _diff_y(proxy_u)
        lap = _laplacian(x).square().mean(dim=1, keepdim=True).sqrt()
        return torch.cat([rigid_mask, fluid_mask, div, proxy_u, proxy_v, curl, motion + lap], dim=1)

    def _limit_correction(self, x, corr):
        reduce_dims = tuple(range(1, x.dim()))
        x_rms = x.float().square().mean(dim=reduce_dims, keepdim=True).sqrt().clamp_min(1e-6)
        corr_rms = corr.float().square().mean(dim=reduce_dims, keepdim=True).sqrt().clamp_min(1e-6)
        max_rms = self.config.max_delta_ratio * x_rms
        scale = (max_rms / corr_rms).clamp(max=1.0)
        return corr * scale.to(corr.dtype)

    def _load_pcli_checkpoint(self):
        if not self.config.pcli_ckpt:
            return None
        if self._pcli_checkpoint is None:
            self._pcli_checkpoint = torch.load(self.config.pcli_ckpt, map_location="cpu")
        return self._pcli_checkpoint

    def _pcli_text_dim(self):
        if int(self.config.pcli_text_dim) > 0:
            return int(self.config.pcli_text_dim)
        checkpoint = self._load_pcli_checkpoint()
        if isinstance(checkpoint, dict):
            ckpt_args = checkpoint.get("args", {})
            if isinstance(ckpt_args, dict):
                return int(ckpt_args.get("pcli_text_dim", ckpt_args.get("text_dim", 0)) or 0)
            state = checkpoint.get("state_dict", {})
        else:
            state = checkpoint or {}
        if isinstance(state, dict) and "text_proj.1.weight" in state:
            return int(state["text_proj.1.weight"].shape[1])
        return 0

    def _build_pcli_adapter(self, z):
        adapter = NSDiffPCLIAdapter(
            latent_channels=z.shape[1],
            physics_channels=7,
            hidden_size=int(self.config.pcli_hidden_size),
            num_heads=int(self.config.pcli_num_heads),
            token_grid=(int(self.config.pcli_token_t), int(self.config.pcli_token_h), int(self.config.pcli_token_w)),
            text_dim=self._pcli_text_dim(),
            init_scale=float(self.config.pcli_init_scale),
        )
        checkpoint = self._load_pcli_checkpoint()
        if checkpoint is not None:
            state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            missing, unexpected = adapter.load_state_dict(state, strict=False)
            if self.logger is not None:
                self.logger.info(
                    "Loaded NS-Diff PCLI adapter from %s (text_dim=%s, missing=%s, unexpected=%s)",
                    self.config.pcli_ckpt,
                    adapter.text_dim,
                    missing,
                    unexpected,
                )
        adapter = adapter.to(device=z.device, dtype=z.dtype).eval()
        return adapter

    def _build_pcli_policy_head(self, z):
        checkpoint = self._load_pcli_checkpoint()
        if not isinstance(checkpoint, dict) or "policy_head" not in checkpoint:
            return None

        ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint.get("args", {}), dict) else {}
        hidden_size = int(ckpt_args.get("policy_hidden_size", self.config.pcli_policy_hidden_size))
        max_scale = float(ckpt_args.get("policy_max_scale", self.config.pcli_policy_max_scale))
        bias_scale = float(ckpt_args.get("policy_bias_scale", self.config.pcli_policy_bias_scale))
        base_feature_dim = z.shape[1] * 4 + 14
        state_feature_dim = checkpoint["policy_head"].get("net.0.weight", None)
        if state_feature_dim is not None:
            feature_dim = int(state_feature_dim.shape[1])
        else:
            feature_dim = base_feature_dim + self._pcli_text_dim()
        policy_head = NSDiffPCLIPolicyHead(
            feature_dim=feature_dim,
            latent_channels=z.shape[1],
            hidden_size=hidden_size,
            max_scale=max_scale,
            bias_scale=bias_scale,
        )
        missing, unexpected = policy_head.load_state_dict(checkpoint["policy_head"], strict=False)
        if self.logger is not None:
            self.logger.info(
                "Loaded NS-Diff PPO policy head from %s (missing=%s, unexpected=%s)",
                self.config.pcli_ckpt,
                missing,
                unexpected,
            )
        return policy_head.to(device=z.device, dtype=z.dtype).eval()

    def _pcli_residual(self, z, step_index, physics_corr=None):
        if not self.config.pcli:
            return None
        if self.pcli_adapter is None:
            self.pcli_adapter = self._build_pcli_adapter(z)
        else:
            self.pcli_adapter = self.pcli_adapter.to(device=z.device, dtype=z.dtype)

        physics_fields = self._physics_fields(z.float(), step_index).to(device=z.device, dtype=z.dtype)
        residual = self.pcli_adapter(z, physics_fields, self._text_cond, self._text_mask)
        if not self._pcli_policy_checked:
            self.pcli_policy_head = self._build_pcli_policy_head(z)
            self._pcli_policy_checked = True
        elif self.pcli_policy_head is not None:
            self.pcli_policy_head = self.pcli_policy_head.to(device=z.device, dtype=z.dtype)

        if self.pcli_policy_head is not None and physics_corr is not None:
            physics_corr = physics_corr.to(device=z.device, dtype=z.dtype)
            features = _pcli_state_features(z, physics_fields, physics_corr).to(device=z.device, dtype=z.dtype)
            expected_dim = int(getattr(self.pcli_policy_head, "feature_dim", features.shape[-1]))
            if expected_dim > features.shape[-1]:
                text_feat = _pool_text_condition(self._text_cond, self._text_mask, z.shape[0])
                if text_feat is None:
                    text_feat = torch.zeros(
                        z.shape[0], expected_dim - features.shape[-1], device=z.device, dtype=z.dtype
                    )
                else:
                    text_feat = text_feat.to(device=z.device, dtype=z.dtype)
                    if text_feat.shape[-1] > expected_dim - features.shape[-1]:
                        text_feat = text_feat[:, : expected_dim - features.shape[-1]]
                    elif text_feat.shape[-1] < expected_dim - features.shape[-1]:
                        pad = expected_dim - features.shape[-1] - text_feat.shape[-1]
                        text_feat = F.pad(text_feat, (0, pad))
                features = torch.cat([features, text_feat], dim=-1)
            residual = self.pcli_policy_head(features, residual, physics_corr)
        self._last_pcli_norm = residual.float().square().mean().sqrt().detach()
        return residual

    def __call__(self, z, v_pred, dt, step_index, total_steps):
        if not self.enabled:
            return v_pred
        if self.config.update_interval > 1 and step_index % self.config.update_interval != 0:
            return v_pred

        weight = self._activation_weight(step_index, total_steps, z.device)
        if float(weight.item()) <= 0.0:
            return v_pred

        dtype = v_pred.dtype
        z_f = z.float()
        v_f = v_pred.float()
        dt_f = dt.float().view(-1, 1, 1, 1, 1).clamp_min(1e-6)

        z_next = z_f + v_f * dt_f
        corr = self._physics_correction(z_next, step_index)
        corr = self._limit_correction(z_next, corr)
        guided_v = v_f + self.config.strength * weight * corr / dt_f
        pcli_residual = self._pcli_residual(z_next.to(dtype), step_index, corr.to(dtype))
        if pcli_residual is not None:
            guided_v = guided_v + self.config.pcli_scale * weight * pcli_residual.float() / dt_f
            if self.config.pcli_debug and self.logger is not None:
                self.logger.info(
                    "NS-Diff PCLI step=%s weight=%.4f residual_rms=%.6f",
                    step_index,
                    float(weight.item()),
                    float(self._last_pcli_norm.item()),
                )
        return guided_v.to(dtype)


def build_nsdiff_guidance(cfg, logger=None, vae=None):
    nsdiff_cfg = cfg.get("nsdiff", None)
    enabled = cfg.get("nsdiff_enabled", None)
    if nsdiff_cfg is None and enabled is None:
        return None

    if nsdiff_cfg is None:
        nsdiff_cfg = {}
    else:
        nsdiff_cfg = dict(nsdiff_cfg)

    if enabled is not None:
        nsdiff_cfg["enabled"] = enabled
    nsdiff_cfg.setdefault("enabled", False)
    guidance = NSDiffLatentGuidance(nsdiff_cfg, vae=vae, logger=logger)

    if logger is not None and guidance.enabled:
        logger.info("NS-Diff latent guidance enabled: %s", guidance.config)
    return guidance


def _str2bool(v):
    if isinstance(v, bool):
        return v
    value = v.lower()
    if value in ("yes", "true", "t", "y", "1"):
        return True
    if value in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def pop_nsdiff_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nsdiff", dest="enabled", default=None, type=_str2bool)
    parser.add_argument("--nsdiff-detector", dest="detector", default=None, choices=["latent", "rgb", "hybrid"])
    parser.add_argument("--nsdiff-strength", dest="strength", default=None, type=float)
    parser.add_argument("--nsdiff-start-ratio", dest="start_ratio", default=None, type=float)
    parser.add_argument("--nsdiff-end-ratio", dest="end_ratio", default=None, type=float)
    parser.add_argument("--nsdiff-update-interval", dest="update_interval", default=None, type=int)
    parser.add_argument("--nsdiff-rgb-decode-interval", dest="rgb_decode_interval", default=None, type=int)
    parser.add_argument("--nsdiff-rgb-max-size", dest="rgb_max_size", default=None, type=int)
    parser.add_argument("--nsdiff-rgb-edge-weight", dest="rgb_edge_weight", default=None, type=float)
    parser.add_argument("--nsdiff-motion-threshold", dest="motion_threshold", default=None, type=float)
    parser.add_argument("--nsdiff-fluid-threshold", dest="fluid_threshold", default=None, type=float)
    parser.add_argument("--nsdiff-viscosity", dest="viscosity", default=None, type=float)
    parser.add_argument("--nsdiff-pressure-weight", dest="pressure_weight", default=None, type=float)
    parser.add_argument("--nsdiff-advection-weight", dest="advection_weight", default=None, type=float)
    parser.add_argument("--nsdiff-pcli", dest="pcli", default=None, type=_str2bool)
    parser.add_argument("--nsdiff-pcli-hidden-size", dest="pcli_hidden_size", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-num-heads", dest="pcli_num_heads", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-token-t", dest="pcli_token_t", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-token-h", dest="pcli_token_h", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-token-w", dest="pcli_token_w", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-text-dim", dest="pcli_text_dim", default=None, type=int)
    parser.add_argument("--nsdiff-pcli-scale", dest="pcli_scale", default=None, type=float)
    parser.add_argument("--nsdiff-pcli-init-scale", dest="pcli_init_scale", default=None, type=float)
    parser.add_argument("--nsdiff-pcli-ckpt", dest="pcli_ckpt", default=None, type=str)
    parser.add_argument("--nsdiff-pcli-debug", dest="pcli_debug", default=None, type=_str2bool)

    if argv is None:
        argv = sys.argv

    parsed, remaining = parser.parse_known_args(argv[1:])
    sys.argv = [argv[0], *remaining]
    return {k: v for k, v in vars(parsed).items() if v is not None}


def apply_nsdiff_args(cfg, nsdiff_args):
    if not nsdiff_args:
        return cfg
    if cfg.get("nsdiff", None) is None:
        cfg.nsdiff = {}
    for key, value in nsdiff_args.items():
        cfg.nsdiff[key] = value
    return cfg


def sample_with_nsdiff(scheduler, nsdiff_guidance=None, **kwargs):
    sample_params = inspect.signature(scheduler.sample).parameters
    if "nsdiff_guidance" in sample_params:
        return scheduler.sample(nsdiff_guidance=nsdiff_guidance, **kwargs)
    if nsdiff_guidance is None or not nsdiff_guidance.enabled:
        return scheduler.sample(**kwargs)
    return _rflow_sample_with_nsdiff(scheduler, nsdiff_guidance=nsdiff_guidance, **kwargs)


def _rflow_sample_with_nsdiff(
    scheduler,
    model,
    text_encoder,
    z,
    prompts,
    device,
    additional_args=None,
    mask=None,
    guidance_scale=None,
    image_cfg_scale=None,
    progress=True,
    neg_prompts=None,
    z_cond=None,
    z_cond_mask=None,
    mask_index=None,
    use_sdedit=False,
    use_oscillation_guidance_for_text=None,
    use_oscillation_guidance_for_image=None,
    nsdiff_guidance=None,
):
    force_num = getattr(scheduler, "force_num", 10)
    scale_image_weight = getattr(scheduler, "scale_image_weight", False)
    initial_image_scale = getattr(scheduler, "initial_image_scale", 1.0)

    if use_oscillation_guidance_for_text is None:
        use_oscillation_guidance_for_text = scheduler.use_oscillation_guidance
    if use_oscillation_guidance_for_image is None:
        use_oscillation_guidance_for_image = scheduler.use_oscillation_guidance

    if z_cond is not None and z_cond_mask is not None:
        z_cond = z_cond * z_cond_mask

    if guidance_scale is None:
        guidance_scale = scheduler.cfg_scale
    if image_cfg_scale is None:
        image_cfg_scale = scheduler.cfg_scale

    n = len(prompts)
    model_args = text_encoder.encode(**text_encoder.tokenize_fn(prompts))
    if nsdiff_guidance is not None:
        nsdiff_guidance.set_text_condition(model_args.get("y"), model_args.get("mask"))
    y_null = text_encoder.null(n)
    if neg_prompts is None:
        if mask_index is not None and len(mask_index) > 0:
            model_args["y"] = torch.cat([model_args["y"], y_null, y_null], 0)
        else:
            model_args["y"] = torch.cat([model_args["y"], y_null], 0)
    else:
        y_null_model_args = text_encoder.encode(**text_encoder.tokenize_fn(neg_prompts))
        if mask_index is not None and len(mask_index) > 0:
            model_args["y"] = torch.cat([model_args["y"], y_null_model_args["y"], y_null_model_args["y"]], 0)
            model_args["mask"] = torch.cat([model_args["mask"], y_null_model_args["mask"], y_null_model_args["mask"]], 0)
        else:
            model_args["y"] = torch.cat([model_args["y"], y_null_model_args["y"]], 0)
            model_args["mask"] = torch.cat([model_args["mask"], y_null_model_args["mask"]], 0)

    if additional_args is not None:
        model_args.update(additional_args)

    timesteps = [(1.0 - i / scheduler.num_sampling_steps) * scheduler.num_timesteps for i in range(scheduler.num_sampling_steps)]
    if scheduler.use_discrete_timesteps:
        timesteps = [int(round(t)) for t in timesteps]
    timesteps = [torch.tensor([t] * z.shape[0], device=device) for t in timesteps]
    if scheduler.use_timestep_transform:
        timesteps = [
            timestep_transform(
                t,
                additional_args,
                scale=scheduler.transform_scale,
                num_timesteps=scheduler.num_timesteps,
                scale_temporal=scheduler.scale_temporal,
            )
            for t in timesteps
        ]

    if mask is not None:
        noise_added = torch.zeros_like(mask, dtype=torch.bool)
        noise_added = noise_added | (mask == 1)

    progress_wrap = tqdm if progress else (lambda x: x)
    for i, t in progress_wrap(enumerate(timesteps)):
        if mask is not None:
            mask_t = mask * scheduler.num_timesteps
            x0 = z.clone()
            x_noise = scheduler.scheduler.add_noise(x0, torch.randn_like(x0), t)

            mask_t_upper = mask_t >= t.unsqueeze(1)
            model_args["x_mask"] = mask_t_upper.repeat(2, 1)
            mask_add_noise = mask_t_upper & ~noise_added

            z = torch.where(mask_add_noise[:, None, :, None, None], x_noise, x0)
            noise_added = mask_t_upper

        if use_sdedit is True and mask_index is not None and len(mask_index) > 0:
            z_noise = scheduler.scheduler.add_noise(z_cond, torch.randn_like(z_cond), t)
            z = torch.where(z_cond_mask == 1, z_noise, z)

        text_gs = guidance_scale
        if use_oscillation_guidance_for_text:
            text_gs = get_oscillation_gs(guidance_scale, i, force_num=force_num)

        if mask_index is not None and len(mask_index) > 0:
            image_gs = image_cfg_scale
            if use_oscillation_guidance_for_image:
                image_gs = get_oscillation_gs(image_cfg_scale, i, force_num=force_num)
            if scale_image_weight and image_gs > initial_image_scale:
                upper_weight = scheduler.scale_weight(
                    image_gs,
                    initial_image_scale,
                    i,
                    len(timesteps),
                    scale_method="decr",
                )
                image_gs = scheduler.scale_temporal_weight(z, upper_weight, initial_image_scale)

            z_in = torch.cat([z, z, z], 0)
            t_in = torch.cat([t, t, t], 0)
            z_cond_in = torch.cat([z_cond, z_cond, torch.zeros_like(z_cond).to(z_cond.device).to(z_cond.dtype)], 0)
            z_cond_mask_in = torch.cat([z_cond_mask, z_cond_mask, z_cond_mask], 0)

            pred = model(
                z_in,
                t_in,
                cond=z_cond_in,
                cond_mask=z_cond_mask_in,
                mask_index=mask_index,
                y_null=y_null.repeat(z_in.shape[0], 1, 1, 1),
                **model_args,
            ).chunk(2, dim=1)[0]
            pred_cond, pred_uncond_text, pred_uncond_all = pred.chunk(3, dim=0)
            v_pred = (
                pred_uncond_all
                + image_gs * (pred_uncond_text - pred_uncond_all)
                + text_gs * (pred_cond - pred_uncond_text)
            )
        else:
            z_in = torch.cat([z, z], 0)
            t_in = torch.cat([t, t], 0)
            pred = model(z_in, t_in, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + text_gs * (pred_cond - pred_uncond)
            if scheduler.use_flaw_fix:
                v_pred = fix_guidance_flaw(v_pred, pred_cond)

        dt = timesteps[i] - timesteps[i + 1] if i < len(timesteps) - 1 else timesteps[i]
        dt = dt / scheduler.num_timesteps
        v_pred = nsdiff_guidance(z=z, v_pred=v_pred, dt=dt, step_index=i, total_steps=len(timesteps))
        z = z + v_pred * dt[:, None, None, None, None]

        if mask is not None:
            z = torch.where(mask_t_upper[:, None, :, None, None], z, x0)

    return z
