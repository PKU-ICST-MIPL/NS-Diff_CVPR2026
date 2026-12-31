import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from mmengine.config import Config
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsdiff import NSDiffGuidanceConfig, NSDiffLatentGuidance
from opensora.datasets.aspect import get_image_size, get_num_frames
from opensora.models.text_encoder.t5 import text_preprocessing
from opensora.registry import MODELS, build_module
from opensora.utils.misc import to_torch_dtype


def parse_args():
    parser = argparse.ArgumentParser(description="Train only the NS-Diff PCLI adapter with frozen OpenSora modules.")
    parser.add_argument("config", help="OpenSora inference config path")
    parser.add_argument("--outputs", default="outputs/nsdiff_pcli", help="directory to save PCLI checkpoints")
    parser.add_argument("--save-name", default="pcli.pt", help="checkpoint filename")
    parser.add_argument("--resume", default="", help="optional PCLI checkpoint to resume from")

    parser.add_argument("--max-steps", default=1000, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--seed", default=1024, type=int)
    parser.add_argument("--save-every", default=200, type=int)
    parser.add_argument("--log-every", default=20, type=int)
    parser.add_argument("--prompt-path", default="physvideobench.txt", help="prompt txt file for text-conditioned PCLI")
    parser.add_argument("--prompt", default=None, type=str, nargs="+", help="optional prompt list overriding --prompt-path")
    parser.add_argument("--no-text-condition", action="store_true", help="disable text conditioning for adapter ablation")
    parser.add_argument("--dummy-text", action="store_true", help="use random text embeddings instead of building text encoder")
    parser.add_argument("--text-dim", default=0, type=int, help="dummy text dimension or override when no text encoder is built")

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
    parser.add_argument("--target-scale", default=1.0, type=float)
    parser.add_argument("--noise-scale", default=1.0, type=float)

    parser.add_argument("--pcli-hidden-size", default=128, type=int)
    parser.add_argument("--pcli-num-heads", default=4, type=int)
    parser.add_argument("--pcli-token-t", default=4, type=int)
    parser.add_argument("--pcli-token-h", default=8, type=int)
    parser.add_argument("--pcli-token-w", default=8, type=int)
    parser.add_argument("--pcli-init-scale", default=0.1, type=float)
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
        raise ValueError("No prompts found for text-conditioned PCLI training")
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


def save_checkpoint(path, adapter, args, step, loss):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "state_dict": adapter.state_dict(),
            "step": step,
            "loss": float(loss),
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

    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
        adapter.load_state_dict(state_dict, strict=False)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_path = os.path.join(args.outputs, args.save_name)

    pbar = tqdm(range(1, args.max_steps + 1), desc="train_pcli")
    last_loss = None
    for step in pbar:
        z = args.noise_scale * torch.randn(args.batch_size, latent_channels, *latent_size, device=device, dtype=dtype)
        step_index = step % 30
        prompt_ids = torch.randint(0, len(prompts), (args.batch_size,))
        batch_prompts = [prompts[int(idx)] for idx in prompt_ids]

        with torch.no_grad():
            text_cond = None
            text_mask = None
            if text_dim > 0:
                if args.dummy_text:
                    text_cond = torch.randn(args.batch_size, 1, 1, text_dim, device=device, dtype=dtype)
                else:
                    text_args = text_encoder.encode(**text_encoder.tokenize_fn(batch_prompts))
                    text_cond = text_args["y"].to(device=device, dtype=dtype)
                    text_mask = text_args.get("mask", None)
                    if text_mask is not None:
                        text_mask = text_mask.to(device=device)
            z_teacher = z.float()
            corr = guidance._physics_correction(z_teacher, step_index)
            corr = guidance._limit_correction(z_teacher, corr)
            target = (args.target_scale * corr).to(dtype)
            physics_fields = guidance._physics_fields(z_teacher, step_index).to(device=device, dtype=dtype)

        pred = adapter(z, physics_fields, text_cond, text_mask)
        loss = F.mse_loss(pred.float(), target.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip)
        optimizer.step()

        last_loss = float(loss.item())
        if step % args.log_every == 0 or step == 1:
            pred_rms = pred.float().square().mean().sqrt().item()
            target_rms = target.float().square().mean().sqrt().item()
            pbar.set_postfix(loss=f"{last_loss:.6f}", pred=f"{pred_rms:.5f}", target=f"{target_rms:.5f}")

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(output_path, adapter, args, step, last_loss)

    save_checkpoint(output_path, adapter, args, args.max_steps, last_loss if last_loss is not None else 0.0)
    print(f"Saved PCLI adapter to {output_path}")


if __name__ == "__main__":
    main()
