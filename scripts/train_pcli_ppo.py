import argparse
import math
import os
import sys
from pathlib import Path

import torch
from torch import nn
from mmengine.config import Config
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsdiff import NSDiffGuidanceConfig, NSDiffLatentGuidance, _pool_text_condition
from opensora.datasets.aspect import get_image_size, get_num_frames
from opensora.models.text_encoder.t5 import text_preprocessing
from opensora.registry import MODELS, build_module
from opensora.utils.misc import to_torch_dtype


class MLPPolicyHead(nn.Module):
    """Lightweight policy head that modulates PCLI residuals with state features."""

    def __init__(self, feature_dim, latent_channels, hidden_size=256, max_scale=0.5, bias_scale=0.05):
        super().__init__()
        self.latent_channels = latent_channels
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


class ValueMLP(nn.Module):
    def __init__(self, feature_dim, hidden_size=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description="PPO train NS-Diff PCLI adapter with frozen OpenSora modules.")
    parser.add_argument("config", help="OpenSora inference config path")
    parser.add_argument("--outputs", default="outputs/nsdiff_pcli_ppo")
    parser.add_argument("--save-name", default="pcli_ppo.pt")
    parser.add_argument("--resume", default="")

    parser.add_argument("--max-updates", default=100, type=int)
    parser.add_argument("--rollout-steps", default=8, type=int)
    parser.add_argument("--ppo-epochs", default=4, type=int)
    parser.add_argument("--mini-batch-size", default=8, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--seed", default=1024, type=int)
    parser.add_argument("--save-every", default=20, type=int)
    parser.add_argument("--log-every", default=1, type=int)
    parser.add_argument("--prompt-path", default="physvideobench.txt", help="prompt txt file for text-conditioned PPO")
    parser.add_argument("--prompt", default=None, type=str, nargs="+", help="optional prompt list overriding --prompt-path")
    parser.add_argument("--no-text-condition", action="store_true", help="disable text conditioning for PPO ablation")
    parser.add_argument("--dummy-text", action="store_true", help="use random text embeddings instead of building text encoder")
    parser.add_argument("--text-dim", default=0, type=int, help="dummy text dimension or override when no text encoder is built")

    parser.add_argument("--gamma", default=0.99, type=float)
    parser.add_argument("--gae-lambda", default=0.95, type=float)
    parser.add_argument("--clip-eps", default=0.2, type=float)
    parser.add_argument("--sigma-p", default=0.1, type=float)
    parser.add_argument("--value-coef", default=0.5, type=float)
    parser.add_argument("--entropy-coef", default=0.0, type=float)
    parser.add_argument("--action-penalty", default=1e-4, type=float)
    parser.add_argument("--dt", default=1 / 30, type=float)

    parser.add_argument("--num-frames", default=None, type=str)
    parser.add_argument("--resolution", default=None, type=str)
    parser.add_argument("--aspect-ratio", default=None, type=str)
    parser.add_argument("--latent-size", default=None, type=int, nargs=3, help="manual latent size: T H W")
    parser.add_argument("--latent-channels", default=16, type=int)
    parser.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--build-vae", action="store_true", help="build frozen VAE; needed for rgb/hybrid detector")

    parser.add_argument("--detector", default="latent", choices=["latent", "rgb", "hybrid"])
    parser.add_argument("--rgb-max-size", default=96, type=int)
    parser.add_argument("--rgb-decode-interval", default=4, type=int)
    parser.add_argument("--motion-threshold", default=0.25, type=float)
    parser.add_argument("--fluid-threshold", default=0.75, type=float)
    parser.add_argument("--max-delta-ratio", default=0.15, type=float)
    parser.add_argument("--noise-scale", default=1.0, type=float)

    parser.add_argument("--pcli-hidden-size", default=128, type=int)
    parser.add_argument("--pcli-num-heads", default=4, type=int)
    parser.add_argument("--pcli-token-t", default=4, type=int)
    parser.add_argument("--pcli-token-h", default=8, type=int)
    parser.add_argument("--pcli-token-w", default=8, type=int)
    parser.add_argument("--pcli-init-scale", default=0.1, type=float)

    parser.add_argument("--policy-hidden-size", default=256, type=int)
    parser.add_argument("--policy-max-scale", default=0.5, type=float)
    parser.add_argument("--policy-bias-scale", default=0.05, type=float)
    parser.add_argument("--value-hidden-size", default=256, type=int)
    return parser.parse_args()


def load_train_prompts(args):
    if args.prompt is not None:
        prompts = args.prompt
    elif args.prompt_path:
        with open(args.prompt_path, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    else:
        prompts = [""]
    if not prompts:
        raise ValueError("No prompts found for text-conditioned PPO training")
    return [text_preprocessing(prompt) for prompt in prompts]


def build_frozen_vae(cfg, args, device, dtype):
    if not args.build_vae:
        return None
    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()
    for param in vae.parameters():
        param.requires_grad_(False)
    return vae


def build_frozen_text_encoder(cfg, args, device, dtype):
    if args.no_text_condition or args.dummy_text:
        return None
    if cfg.get("text_encoder", None) is None:
        raise ValueError("Config has no text_encoder; use --dummy-text or --no-text-condition")
    text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
    if hasattr(text_encoder, "t5"):
        text_encoder.t5.model.eval()
        for param in text_encoder.t5.model.parameters():
            param.requires_grad_(False)
    return text_encoder


def get_latent_shape(cfg, args, vae):
    if args.latent_size is not None:
        return tuple(args.latent_size)

    num_frames = get_num_frames(args.num_frames or str(cfg.num_frames))
    image_size = cfg.get("image_size", None)
    if image_size is None:
        resolution = args.resolution or cfg.get("resolution", None)
        aspect_ratio = args.aspect_ratio or cfg.get("aspect_ratio", None)
        if resolution is None or aspect_ratio is None:
            raise ValueError("Need --latent-size or config/args resolution + aspect-ratio")
        image_size = get_image_size(resolution, aspect_ratio)

    if vae is None:
        raise ValueError("Need --latent-size when --build-vae is not set")
    return tuple(vae.get_latent_size((num_frames, *image_size)))


def state_features(z, physics_fields, physics_corr, text_feat=None):
    reduce_dims = tuple(range(2, z.dim()))
    z_mean = z.float().mean(dim=reduce_dims)
    z_std = z.float().std(dim=reduce_dims).clamp_min(1e-6)
    phys_mean = physics_fields.float().mean(dim=reduce_dims)
    phys_std = physics_fields.float().std(dim=reduce_dims).clamp_min(1e-6)
    corr_mean = physics_corr.float().mean(dim=reduce_dims)
    corr_std = physics_corr.float().std(dim=reduce_dims).clamp_min(1e-6)
    features = [z_mean, z_std, phys_mean, phys_std, corr_mean, corr_std]
    if text_feat is not None:
        features.append(text_feat.float())
    return torch.cat(features, dim=-1)


def encode_text_batch(args, text_encoder, prompts, device, dtype):
    if args.no_text_condition:
        return None, None, None
    if args.dummy_text:
        text_dim = int(args.text_dim or 4096)
        text_cond = torch.randn(len(prompts), 1, 1, text_dim, device=device, dtype=dtype)
        text_feat = text_cond.squeeze(1).squeeze(1).float()
        return text_cond, None, text_feat.to(dtype)
    text_args = text_encoder.encode(**text_encoder.tokenize_fn(prompts))
    text_cond = text_args["y"].to(device=device, dtype=dtype)
    text_mask = text_args.get("mask", None)
    if text_mask is not None:
        text_mask = text_mask.to(device=device)
    text_feat = _pool_text_condition(text_cond, text_mask, len(prompts)).to(device=device, dtype=dtype)
    return text_cond, text_mask, text_feat


def gaussian_logprob(action, mean, sigma):
    var = sigma * sigma
    log_scale = math.log(sigma)
    log_probs = -0.5 * ((action - mean).float().pow(2) / var + 2 * log_scale + math.log(2 * math.pi))
    return log_probs.flatten(1).mean(dim=1)


def gaussian_entropy(sigma):
    return 0.5 * (1.0 + math.log(2 * math.pi * sigma * sigma))


def physics_energy(guidance, z, step_index):
    corr = guidance._physics_correction(z.float(), step_index)
    return corr.float().square().flatten(1).mean(dim=1)


def compute_gae(rewards, values, gamma, gae_lambda):
    steps, batch = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(batch, device=rewards.device)
    next_value = torch.zeros(batch, device=rewards.device)
    for t in reversed(range(steps)):
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * gae_lambda * last_gae
        advantages[t] = last_gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def save_checkpoint(path, adapter, policy_head, value_net, args, update, stats):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "state_dict": adapter.state_dict(),
            "policy_head": policy_head.state_dict(),
            "value_net": value_net.state_dict(),
            "update": update,
            "stats": stats,
            "args": vars(args),
        },
        path,
    )


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(args.dtype or "fp32")
    if device == "cpu":
        dtype = torch.float32

    prompts = load_train_prompts(args)
    vae = build_frozen_vae(cfg, args, device, dtype)
    text_encoder = build_frozen_text_encoder(cfg, args, device, dtype)
    if args.no_text_condition:
        text_dim = 0
    elif args.dummy_text:
        text_dim = int(args.text_dim or 4096)
    else:
        text_dim = int(getattr(text_encoder, "output_dim", args.text_dim or 0))
    args.pcli_text_dim = text_dim

    latent_size = get_latent_shape(cfg, args, vae)
    latent_channels = int(args.latent_channels)
    if vae is not None:
        latent_channels = int(getattr(vae, "out_channels", latent_channels))

    guidance_cfg = NSDiffGuidanceConfig(
        enabled=True,
        detector=args.detector,
        update_interval=1,
        start_ratio=0.0,
        end_ratio=1.0,
        rgb_decode_interval=args.rgb_decode_interval,
        rgb_max_size=args.rgb_max_size,
        motion_threshold=args.motion_threshold,
        fluid_threshold=args.fluid_threshold,
        max_delta_ratio=args.max_delta_ratio,
        pcli=True,
        pcli_hidden_size=args.pcli_hidden_size,
        pcli_num_heads=args.pcli_num_heads,
        pcli_token_t=args.pcli_token_t,
        pcli_token_h=args.pcli_token_h,
        pcli_token_w=args.pcli_token_w,
        pcli_text_dim=text_dim,
        pcli_init_scale=args.pcli_init_scale,
    )
    guidance = NSDiffLatentGuidance(guidance_cfg, vae=vae)

    probe = torch.randn(1, latent_channels, *latent_size, device=device, dtype=dtype)
    adapter = guidance._build_pcli_adapter(probe).train()
    guidance.pcli_adapter = adapter

    feature_dim = latent_channels * 4 + 14 + text_dim
    policy_head = MLPPolicyHead(
        feature_dim=feature_dim,
        latent_channels=latent_channels,
        hidden_size=args.policy_hidden_size,
        max_scale=args.policy_max_scale,
        bias_scale=args.policy_bias_scale,
    ).to(device=device, dtype=dtype)
    value_net = ValueMLP(feature_dim, hidden_size=args.value_hidden_size).to(device=device, dtype=dtype)

    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        adapter.load_state_dict(state.get("state_dict", state), strict=False)
        if isinstance(state, dict) and "policy_head" in state:
            policy_head.load_state_dict(state["policy_head"], strict=False)
        if isinstance(state, dict) and "value_net" in state:
            value_net.load_state_dict(state["value_net"], strict=False)

    optimizer = torch.optim.AdamW(
        list(adapter.parameters()) + list(policy_head.parameters()) + list(value_net.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    output_path = os.path.join(args.outputs, args.save_name)

    pbar = tqdm(range(1, args.max_updates + 1), desc="train_pcli_ppo")
    last_stats = {}
    for update in pbar:
        z = args.noise_scale * torch.randn(
            args.batch_size, latent_channels, *latent_size, device=device, dtype=dtype
        )
        prompt_ids = torch.randint(0, len(prompts), (args.batch_size,))
        batch_prompts = [prompts[int(idx)] for idx in prompt_ids]
        with torch.no_grad():
            text_cond, text_mask, text_feat = encode_text_batch(args, text_encoder, batch_prompts, device, dtype)

        z_buf = []
        physics_buf = []
        corr_buf = []
        feat_buf = []
        text_cond_buf = []
        text_mask_buf = []
        action_buf = []
        old_logprob_buf = []
        reward_buf = []
        value_buf = []

        for rollout_step in range(args.rollout_steps):
            step_index = rollout_step % 30
            with torch.no_grad():
                z_float = z.float()
                physics_fields = guidance._physics_fields(z_float, step_index).to(device=device, dtype=dtype)
                corr = guidance._physics_correction(z_float, step_index)
                corr = guidance._limit_correction(z_float, corr).to(device=device, dtype=dtype)
                features = state_features(z, physics_fields, corr, text_feat).to(device=device, dtype=dtype)
                base_energy = physics_energy(guidance, z, step_index)

            pcli_residual = adapter(z, physics_fields, text_cond, text_mask)
            mean = policy_head(features, pcli_residual, corr)
            noise = torch.randn_like(mean)
            action = mean + args.sigma_p * noise
            old_logprob = gaussian_logprob(action.detach(), mean.detach(), args.sigma_p)
            value = value_net(features)

            z_next = (z.float() + args.dt * action.float()).to(dtype)
            with torch.no_grad():
                next_energy = physics_energy(guidance, z_next, step_index)
                action_cost = action.float().square().flatten(1).mean(dim=1)
                reward = base_energy - next_energy - args.action_penalty * action_cost

            z_buf.append(z.detach())
            physics_buf.append(physics_fields.detach())
            corr_buf.append(corr.detach())
            feat_buf.append(features.detach())
            if text_cond is not None:
                text_cond_buf.append(text_cond.detach())
            if text_mask is not None:
                text_mask_buf.append(text_mask.detach())
            action_buf.append(action.detach())
            old_logprob_buf.append(old_logprob.detach())
            reward_buf.append(reward.detach())
            value_buf.append(value.detach())
            z = z_next.detach()

        rewards = torch.stack(reward_buf, dim=0)
        values = torch.stack(value_buf, dim=0)
        advantages, returns = compute_gae(rewards, values, args.gamma, args.gae_lambda)
        flat_adv = advantages.flatten()
        flat_returns = returns.flatten()
        flat_adv = (flat_adv - flat_adv.mean()) / flat_adv.std().clamp_min(1e-6)

        z_all = torch.cat(z_buf, dim=0)
        physics_all = torch.cat(physics_buf, dim=0)
        corr_all = torch.cat(corr_buf, dim=0)
        features_all = torch.cat(feat_buf, dim=0)
        text_cond_all = torch.cat(text_cond_buf, dim=0) if text_cond_buf else None
        text_mask_all = torch.cat(text_mask_buf, dim=0) if text_mask_buf else None
        action_all = torch.cat(action_buf, dim=0)
        old_logprob_all = torch.cat(old_logprob_buf, dim=0)

        num_samples = z_all.shape[0]
        indices = torch.arange(num_samples, device=device)
        policy_loss_acc = 0.0
        value_loss_acc = 0.0
        entropy_acc = 0.0
        num_batches = 0

        for _ in range(args.ppo_epochs):
            perm = indices[torch.randperm(num_samples, device=device)]
            for start in range(0, num_samples, args.mini_batch_size):
                mb = perm[start : start + args.mini_batch_size]
                mb_text_cond = text_cond_all[mb] if text_cond_all is not None else None
                mb_text_mask = text_mask_all[mb] if text_mask_all is not None else None
                pcli_residual = adapter(z_all[mb], physics_all[mb], mb_text_cond, mb_text_mask)
                mean = policy_head(features_all[mb], pcli_residual, corr_all[mb])
                new_logprob = gaussian_logprob(action_all[mb], mean, args.sigma_p)
                ratio = torch.exp(new_logprob - old_logprob_all[mb])

                adv = flat_adv[mb]
                unclipped = ratio * adv
                clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * adv
                policy_loss = -torch.min(unclipped, clipped).mean()

                value = value_net(features_all[mb])
                value_loss = (value - flat_returns[mb]).pow(2).mean()
                entropy = torch.tensor(gaussian_entropy(args.sigma_p), device=device, dtype=value.dtype)
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(adapter.parameters()) + list(policy_head.parameters()) + list(value_net.parameters()),
                        args.grad_clip,
                    )
                optimizer.step()

                policy_loss_acc += float(policy_loss.item())
                value_loss_acc += float(value_loss.item())
                entropy_acc += float(entropy.item())
                num_batches += 1

        last_stats = {
            "reward": float(rewards.mean().item()),
            "return": float(returns.mean().item()),
            "adv": float(advantages.mean().item()),
            "policy_loss": policy_loss_acc / max(num_batches, 1),
            "value_loss": value_loss_acc / max(num_batches, 1),
            "entropy": entropy_acc / max(num_batches, 1),
        }
        if update % args.log_every == 0 or update == 1:
            pbar.set_postfix(
                reward=f"{last_stats['reward']:.6f}",
                pi=f"{last_stats['policy_loss']:.5f}",
                v=f"{last_stats['value_loss']:.5f}",
            )

        if args.save_every > 0 and update % args.save_every == 0:
            save_checkpoint(output_path, adapter, policy_head, value_net, args, update, last_stats)

    save_checkpoint(output_path, adapter, policy_head, value_net, args, args.max_updates, last_stats)
    print(f"Saved PPO-trained PCLI adapter to {output_path}")


if __name__ == "__main__":
    main()
