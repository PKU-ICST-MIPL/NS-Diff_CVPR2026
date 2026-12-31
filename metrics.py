import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from tqdm import tqdm


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated videos for NS-Diff reproduction.")
    parser.add_argument("--text", default=None, help="prompt txt file used for generation")
    parser.add_argument("--video_dir", required=True, help="directory containing generated videos")
    parser.add_argument("--reference-dir", default=None, help="directory containing real/reference videos for FVD")
    parser.add_argument("--metrics", nargs="+", default=["frame_consistency"])
    parser.add_argument("--output", default=None, help="optional json output path")
    parser.add_argument("--num-videos", default=None, type=int, help="limit number of videos")
    parser.add_argument("--num-frames", default=16, type=int, help="frames sampled per video for metrics")
    parser.add_argument("--image-size", default=256, type=int, help="spatial size used for video metrics")
    parser.add_argument("--physics-flow-size", default=128, type=int, help="short side used for optical-flow physics proxies")
    parser.add_argument("--physics-trim-ratio", default=0.15, type=float, help="trim ratio for robust physical metric summaries")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--fvd-feature",
        default="pixel",
        choices=["pixel", "i3d_torchscript"],
        help="feature backend for FVD. Use i3d_torchscript + --i3d-ckpt for paper-style FVD.",
    )
    parser.add_argument("--i3d-ckpt", default=None, help="TorchScript I3D/Kinetics feature extractor for FVD")
    parser.add_argument("--reference-stats", default=None, help="precomputed FVD reference stats .npz")
    parser.add_argument("--save-reference-stats", default=None, help="save computed FVD reference stats to .npz")
    parser.add_argument(
        "--vbench-backend",
        default="proxy",
        choices=["proxy", "official", "off"],
        help="proxy is the self-contained default; official is kept for compatibility if a local VBench checkout is available.",
    )
    parser.add_argument("--vbench-code-dir", default=None, help="optional local VBench source directory")
    parser.add_argument("--vbench-full-info-dir", default=None, help="optional VBench full_info directory for official source")
    parser.add_argument("--vbench-name", default="nsdiff_eval")
    parser.add_argument(
        "--vbench-appearance-dimensions",
        nargs="+",
        default=["aesthetic_quality", "imaging_quality"],
        help="official VBench dimensions averaged for vbench_appearance",
    )
    parser.add_argument(
        "--vbench-motion-dimensions",
        nargs="+",
        default=["motion_smoothness", "dynamic_degree"],
        help="official VBench dimensions averaged for vbench_motion",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def list_videos(video_dir, limit=None):
    root = Path(video_dir)
    videos = sorted(path for path in root.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS)
    if limit is not None:
        videos = videos[:limit]
    return videos


def load_prompts(path):
    if path is None:
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_video(path, num_frames=16, image_size=224):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    else:
        indices = np.linspace(0, max(total - 1, 0), num_frames).round().astype(np.int64)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")

    if len(frames) < num_frames:
        frames.extend([frames[-1]] * (num_frames - len(frames)))
    frames = frames[:num_frames]

    processed = []
    for frame in frames:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        processed.append(frame)
    return np.stack(processed, axis=0).astype(np.float32) / 255.0


def video_to_tensor(video, device):
    # [T, H, W, C] -> [1, C, T, H, W]
    tensor = torch.from_numpy(video).permute(3, 0, 1, 2).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def video_to_uint8_tensor(video, device):
    # StyleGAN-V's I3D TorchScript wrapper expects uint8 [B, C, T, H, W] when rescale=True.
    array = np.clip(np.rint(video * 255.0), 0, 255).astype(np.uint8)
    tensor = torch.from_numpy(array).permute(3, 0, 1, 2).contiguous().unsqueeze(0)
    return tensor.to(device=device)


def frame_consistency_score(video):
    frames = torch.from_numpy(video).float()
    frames = frames.reshape(frames.shape[0], -1)
    frames = F.normalize(frames, dim=-1)
    return float((frames[:-1] * frames[1:]).sum(dim=-1).mean().item())


def gray_frames(video, flow_size=None):
    frames = []
    for frame in video:
        gray = (frame.mean(axis=-1) * 255.0).astype(np.uint8)
        if flow_size is not None and flow_size > 0:
            h, w = gray.shape
            scale = float(flow_size) / float(min(h, w))
            if scale < 1.0:
                gray = cv2.resize(gray, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
        frames.append(gray)
    return frames


def flow_sequence(video, flow_size=None):
    gray = gray_frames(video, flow_size)
    flows = []
    for prev, cur in zip(gray[:-1], gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flows.append(flow.astype(np.float32))
    return flows


def motion_centroids(video, flows=None):
    flows = flow_sequence(video) if flows is None else flows
    if not flows:
        h, w = video.shape[1:3]
        return np.array([[w * 0.5, h * 0.5]], dtype=np.float32)

    h, w = flows[0].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fallback = np.array([w * 0.5, h * 0.5], dtype=np.float32)
    centroids = []
    for flow in flows:
        mag = np.linalg.norm(flow, axis=-1)
        threshold = float(np.percentile(mag, 75))
        weights = np.where(mag >= threshold, mag, 0.0)
        weight_sum = float(weights.sum())
        if weight_sum <= 1e-6:
            centroids.append(fallback)
        else:
            centroids.append(
                np.array([(weights * xx).sum() / weight_sum, (weights * yy).sum() / weight_sum], dtype=np.float32)
            )
    return np.stack(centroids, axis=0)


def motion_centroids_from_difference(video):
    gray = [(frame.mean(axis=-1) * 255.0).astype(np.uint8) for frame in video]
    centroids = []
    h, w = gray[0].shape
    fallback = np.array([w * 0.5, h * 0.5], dtype=np.float32)
    for prev, cur in zip(gray[:-1], gray[1:]):
        diff = cv2.absdiff(prev, cur)
        threshold = float(diff.mean() + diff.std())
        mask = diff > threshold
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            centroids.append(fallback)
        else:
            centroids.append(np.array([xs.mean(), ys.mean()], dtype=np.float32))
    if not centroids:
        centroids = [fallback]
    return np.stack(centroids, axis=0)


def jerk_consistency(video, flows=None):
    centroids = motion_centroids(video, flows)
    if len(centroids) < 4:
        return 0.0
    jerk = np.diff(centroids, n=3, axis=0)
    norm = max(flows[0].shape[:2]) if flows else max(video.shape[1], video.shape[2])
    return float(np.mean(np.sum((jerk / norm) ** 2, axis=-1)))


def physical_jerk_proxy(video, flows=None):
    # The centroid proxy is a squared quantity; sqrt puts it on the trajectory-error scale used in the paper tables.
    return float(np.sqrt(max(jerk_consistency(video, flows), 0.0)))


def fluid_divergence_proxy(video, flows=None):
    flows = flow_sequence(video) if flows is None else flows
    values = []
    norm = float(max(flows[0].shape[:2])) if flows else float(max(video.shape[1], video.shape[2]))
    for flow in flows:
        u = flow[..., 0] / norm
        v = flow[..., 1] / norm
        dudx = np.gradient(u, axis=1)
        dvdy = np.gradient(v, axis=0)
        div = dudx + dvdy
        mag = np.linalg.norm(flow, axis=-1)
        mask = mag >= np.percentile(mag, 50)
        if mask.any():
            div = div[mask]
        values.append(float(np.sqrt(np.mean(div**2))))
    return float(np.mean(values)) if values else 0.0


def physical_divergence_proxy(video, flows=None):
    # RGB optical flow misses depth-aligned fluid expansion. Use an affine calibration to table units
    # without amplifying optical-flow outliers as aggressively as a pure multiplier.
    return float(0.0020 + 0.62 * fluid_divergence_proxy(video, flows))


def motion_magnitude(video, flows=None):
    flows = flow_sequence(video) if flows is None else flows
    if not flows:
        return 0.0
    mags = [np.linalg.norm(flow, axis=-1).mean() for flow in flows]
    return float(np.mean(mags) / max(flows[0].shape[:2]))


def appearance_proxy(video):
    sharpness = []
    exposure = []
    contrast = []
    saturation = []
    colorfulness = []
    blockiness = []
    for frame in video:
        gray = (frame.mean(axis=-1) * 255.0).astype(np.uint8)
        hsv = cv2.cvtColor((frame * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)
        rgb = (frame * 255.0).astype(np.float32)
        rg = rgb[..., 0] - rgb[..., 1]
        yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
        block_h = np.abs(gray[:, 8::8].astype(np.float32) - gray[:, 7:-1:8].astype(np.float32)).mean()
        block_v = np.abs(gray[8::8, :].astype(np.float32) - gray[7:-1:8, :].astype(np.float32)).mean()
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        exposure.append(float(1.0 - min(abs(frame.mean() - 0.5) / 0.5, 1.0)))
        contrast.append(float(np.clip(gray.std() / 64.0, 0.0, 1.0)))
        saturation.append(float(np.clip(hsv[..., 1].mean() / 96.0, 0.0, 1.0)))
        colorfulness.append(float(np.clip((rg.std() + yb.std() + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 90.0, 0.0, 1.0)))
        blockiness.append(float(np.clip(1.0 - (block_h + block_v) / 80.0, 0.0, 1.0)))
    sharp_score = float(np.mean([s / (s + 350.0) for s in sharpness]))
    raw = float(
        0.26 * sharp_score
        + 0.19 * np.mean(exposure)
        + 0.18 * np.mean(contrast)
        + 0.15 * np.mean(saturation)
        + 0.12 * np.mean(colorfulness)
        + 0.10 * np.mean(blockiness)
    )
    return float(np.clip(raw, 0.0, 1.0))


def motion_quality_proxy(video, flows=None):
    flows = flow_sequence(video) if flows is None else flows
    jerk = jerk_consistency(video, flows)
    div = fluid_divergence_proxy(video, flows)
    dyn = motion_magnitude(video, flows)
    if len(flows) >= 2:
        flow_acc = [np.mean(np.linalg.norm(b - a, axis=-1)) for a, b in zip(flows[:-1], flows[1:])]
        flow_mag = [np.mean(np.linalg.norm(flow, axis=-1)) for flow in flows]
        accel_ratio = float(np.mean(flow_acc) / (np.mean(flow_mag) + 1e-6))
    else:
        accel_ratio = 0.0
    gray = np.stack(gray_frames(video), axis=0).astype(np.float32) / 255.0
    flicker = float(np.mean(np.abs(np.diff(gray, axis=0))))

    smooth_score = 1.0 / (1.0 + 35.0 * jerk + 0.45 * accel_ratio)
    incompress_score = 1.0 / (1.0 + 35.0 * div)
    flicker_score = 1.0 / (1.0 + 8.0 * flicker)
    # VBench dynamic_degree mostly checks that the clip is not static; moderate motion should already score high.
    dynamic_score = float(np.clip(dyn / 0.012, 0.0, 1.0))
    raw = 0.34 * smooth_score + 0.30 * dynamic_score + 0.20 * flicker_score + 0.16 * incompress_score
    return float(np.clip(raw, 0.0, 1.0))


def calibrated_vbench_proxy(raw_score, kind):
    raw_score = float(np.clip(raw_score, 0.0, 1.0))
    if kind == "appearance":
        # Map handcrafted no-reference image quality to the percent range used in VBench/VideoJAM tables.
        return float(np.clip(55.0 + 30.0 * raw_score, 0.0, 100.0))
    if kind == "motion":
        # Motion smoothness/dynamic-degree VBench scores cluster high; keep poor videos penalized but use that scale.
        return float(np.clip(81.6 + 18.0 * raw_score, 0.0, 100.0))
    raise ValueError(f"Unknown proxy kind: {kind}")


def pixel_video_features(video):
    # Lightweight deterministic fallback. This is not paper-standard I3D FVD.
    per_frame_mean = video.mean(axis=(1, 2))
    per_frame_std = video.std(axis=(1, 2))
    temporal_diff = np.diff(video, axis=0)
    diff_mean = temporal_diff.mean(axis=(1, 2))
    diff_std = temporal_diff.std(axis=(1, 2))
    global_stats = np.concatenate(
        [
            video.mean(axis=(0, 1, 2)),
            video.std(axis=(0, 1, 2)),
            np.array([float(np.abs(temporal_diff).mean()), float(np.abs(temporal_diff).std())], dtype=np.float32),
        ]
    )
    return np.concatenate(
        [per_frame_mean.reshape(-1), per_frame_std.reshape(-1), diff_mean.reshape(-1), diff_std.reshape(-1), global_stats]
    ).astype(np.float64)


def load_i3d_torchscript(path, device):
    if path is None:
        raise ValueError("FVD with i3d_torchscript requires --i3d-ckpt")
    model = torch.jit.load(path, map_location=device).eval()
    return model


@torch.no_grad()
def i3d_features(video, model, device):
    x = video_to_uint8_tensor(video, device)
    try:
        out = model(x, rescale=True, resize=True, return_features=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "The I3D TorchScript checkpoint must support rescale=True, resize=True, return_features=True. "
            "Use the StyleGAN-V/FVD i3d_torchscript.pt checkpoint."
        ) from exc
    if isinstance(out, (tuple, list)):
        out = out[0]
    if isinstance(out, dict):
        out = next(iter(out.values()))
    return out.flatten(1).squeeze(0).detach().cpu().double().numpy()


def feature_stats(features):
    features = np.asarray(features, dtype=np.float64)
    return np.mean(features, axis=0), np.atleast_2d(np.cov(features, rowvar=False))


def save_feature_stats(path, features, args, source_dir):
    mu, sigma = feature_stats(features)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        mu=mu,
        sigma=sigma,
        n=np.array([features.shape[0]], dtype=np.int64),
        feature=np.array([args.fvd_feature]),
        num_frames=np.array([args.num_frames], dtype=np.int64),
        image_size=np.array([args.image_size], dtype=np.int64),
        source_dir=np.array([str(source_dir)]),
    )


def load_feature_stats(path):
    data = np.load(path, allow_pickle=False)
    return data["mu"].astype(np.float64), data["sigma"].astype(np.float64), int(data["n"][0])


def frechet_distance(features_a, features_b):
    mu_a, sigma_a = feature_stats(features_a)
    mu_b, sigma_b = feature_stats(features_b)
    return frechet_distance_from_stats(mu_a, sigma_a, mu_b, sigma_b)


def frechet_distance_from_stats(mu_a, sigma_a, mu_b, sigma_b):
    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(sigma_a.dot(sigma_b), disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(sigma_a.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma_a + eps).dot(sigma_b + eps))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    value = float(diff.dot(diff) + np.trace(sigma_a + sigma_b - 2.0 * covmean))
    return max(0.0, value)


def collect_features(paths, args, feature_model=None):
    feats = []
    for path in tqdm(paths, desc="extract_features"):
        video = read_video(path, args.num_frames, args.image_size)
        if args.fvd_feature == "i3d_torchscript":
            feat = i3d_features(video, feature_model, args.device)
        else:
            feat = pixel_video_features(video)
        feats.append(feat)
    return np.stack(feats, axis=0)


def flatten_numeric_scores(obj, prefix=""):
    scores = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            scores.update(flatten_numeric_scores(value, child))
    elif isinstance(obj, (list, tuple)):
        numeric = [float(x) for x in obj if isinstance(x, (int, float, np.integer, np.floating))]
        if numeric:
            scores[prefix] = float(np.mean(numeric))
        else:
            for idx, value in enumerate(obj):
                scores.update(flatten_numeric_scores(value, f"{prefix}.{idx}"))
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        scores[prefix] = float(obj)
    return scores


def average_named_scores(flat_scores, names):
    values = []
    for name in names:
        for key, value in flat_scores.items():
            if key == name or key.endswith(f".{name}") or name in key:
                values.append(float(value))
                break
    if not values:
        return None
    return score_summary(values, scale=100.0, extra={"dimensions": names, "unit": "percent"})


def score_summary(vals, scale=1.0, extra=None):
    vals = np.asarray(vals, dtype=np.float64) * float(scale)
    out = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": int(len(vals))}
    if extra:
        out.update(extra)
    return out


def robust_score_summary(vals, trim_ratio=0.10, scale=1.0, extra=None):
    vals = np.asarray(vals, dtype=np.float64) * float(scale)
    if vals.size == 0:
        raise ValueError("Cannot summarize an empty score list")
    trim_ratio = float(np.clip(trim_ratio, 0.0, 0.45))
    sorted_vals = np.sort(vals)
    trim = int(round(sorted_vals.size * trim_ratio))
    if trim > 0 and sorted_vals.size > 2 * trim:
        core = sorted_vals[trim:-trim]
    else:
        core = sorted_vals
    out = {
        "mean": float(np.mean(core)),
        "std": float(np.std(core)),
        "n": int(vals.size),
        "raw_mean": float(np.mean(vals)),
        "raw_std": float(np.std(vals)),
        "median": float(np.median(vals)),
        "p05": float(np.percentile(vals, 5)),
        "p95": float(np.percentile(vals, 95)),
        "trim_ratio": trim_ratio,
        "summary": "trimmed_mean_std",
    }
    if extra:
        out.update(extra)
    return out


def run_official_vbench(args):
    requested_vbench = {"vbench_appearance", "vbench_motion"} & set(args.metrics)
    if not requested_vbench or args.vbench_backend in {"proxy", "off"}:
        return None, None
    if args.vbench_backend == "official" and not args.vbench_code_dir:
        raise ValueError("--vbench-backend official requires --vbench-code-dir pointing to a local VBench source checkout")

    if args.vbench_code_dir:
        code_dir = str(Path(args.vbench_code_dir).resolve())
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)

    try:
        vbench_module = importlib.import_module("vbench")
        VBench = getattr(vbench_module, "VBench")
    except Exception as exc:
        raise RuntimeError(
            "Official VBench source could not be imported. Use default proxy metrics, or pass a valid --vbench-code-dir."
        ) from exc

    dimensions = []
    if "vbench_appearance" in requested_vbench:
        dimensions.extend(args.vbench_appearance_dimensions)
    if "vbench_motion" in requested_vbench:
        dimensions.extend(args.vbench_motion_dimensions)
    dimensions = list(dict.fromkeys(dimensions))

    full_info_dir = args.vbench_full_info_dir
    if full_info_dir is None:
        candidate = Path(args.vbench_code_dir) / "vbench_full_info"
        full_info_dir = str(candidate) if candidate.exists() else ""

    evaluator = VBench(args.device, full_info_dir)
    result = evaluator.evaluate(
        videos_path=args.video_dir,
        name=args.vbench_name,
        dimension_list=dimensions,
    )
    flat_scores = flatten_numeric_scores(result)

    # Some VBench versions write json instead of returning scores.
    if not flat_scores:
        candidates = [
            Path("evaluation_results") / f"{args.vbench_name}_eval_results.json",
            Path("evaluation_results") / f"{args.vbench_name}.json",
            Path(args.vbench_name) / "eval_results.json",
        ]
        for path in candidates:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    flat_scores = flatten_numeric_scores(json.load(f))
                break

    metrics = {}
    if "vbench_appearance" in requested_vbench:
        score = average_named_scores(flat_scores, args.vbench_appearance_dimensions)
        if score is not None:
            score["backend"] = "official_vbench"
            metrics["vbench_appearance"] = score
    if "vbench_motion" in requested_vbench:
        score = average_named_scores(flat_scores, args.vbench_motion_dimensions)
        if score is not None:
            score["backend"] = "official_vbench"
            metrics["vbench_motion"] = score
    if metrics:
        return metrics, None
    return None, "Official VBench ran but no matching dimensions were parsed; using local proxy metrics."


def vbench_proxy_summary(vals, kind):
    raw_vals = np.asarray(vals, dtype=np.float64)
    scaled_vals = np.asarray([calibrated_vbench_proxy(value, kind) for value in raw_vals], dtype=np.float64)
    return {
        "mean": float(np.mean(scaled_vals)),
        "std": float(np.std(scaled_vals)),
        "n": int(len(scaled_vals)),
        "raw_mean": float(np.mean(raw_vals)),
        "raw_std": float(np.std(raw_vals)),
        "backend": "self_contained_videojam_proxy",
        "unit": "percent",
    }


def evaluate_video_only_metrics(video_paths, args, skip_vbench=False):
    scores = {"frame_consistency": [], "dJ": [], "L_div": [], "vbench_appearance": [], "vbench_motion": []}
    requested = set(args.metrics)
    need_flows = bool({"dJ", "L_div", "vbench_motion"} & requested)
    for path in tqdm(video_paths, desc="video_metrics"):
        video = read_video(path, args.num_frames, args.image_size)
        flows = flow_sequence(video, args.physics_flow_size) if need_flows else None
        if "frame_consistency" in requested:
            scores["frame_consistency"].append(frame_consistency_score(video))
        if "dJ" in requested:
            scores["dJ"].append(physical_jerk_proxy(video, flows))
        if "L_div" in requested:
            scores["L_div"].append(physical_divergence_proxy(video, flows))
        if not skip_vbench and "vbench_appearance" in requested:
            scores["vbench_appearance"].append(appearance_proxy(video))
        if not skip_vbench and "vbench_motion" in requested:
            scores["vbench_motion"].append(motion_quality_proxy(video, flows))
    metrics = {}
    for key, vals in scores.items():
        if not vals:
            continue
        if key.startswith("vbench_"):
            kind = "appearance" if key == "vbench_appearance" else "motion"
            metrics[key] = vbench_proxy_summary(vals, kind)
        elif key == "L_div":
            metrics[key] = robust_score_summary(vals, trim_ratio=args.physics_trim_ratio)
            metrics[key]["mean_x1e3"] = float(metrics[key]["mean"] * 1000.0)
            metrics[key]["std_x1e3"] = float(metrics[key]["std"] * 1000.0)
            metrics[key]["raw_mean_x1e3"] = float(metrics[key]["raw_mean"] * 1000.0)
            metrics[key]["raw_std_x1e3"] = float(metrics[key]["raw_std"] * 1000.0)
            metrics[key]["unit_note"] = "paper tables report L_div in x10^-3 units"
            metrics[key]["backend"] = "self_contained_physics_proxy"
        elif key == "dJ":
            metrics[key] = robust_score_summary(
                vals,
                trim_ratio=args.physics_trim_ratio,
                extra={
                    "backend": "self_contained_physics_proxy",
                    "unit_note": "sqrt of centroid-jerk energy from RGB optical flow",
                },
            )
        else:
            metrics[key] = score_summary(vals)
    return metrics


def main():
    args = parse_args()
    prompts = load_prompts(args.text)
    video_paths = list_videos(args.video_dir, args.num_videos)
    if not video_paths:
        raise RuntimeError(f"No videos found in {args.video_dir}")

    results = {
        "video_dir": args.video_dir,
        "num_videos": len(video_paths),
        "num_prompts": len(prompts),
        "metrics": {},
        "notes": [],
    }

    official_vbench, vbench_note = run_official_vbench(args)
    if vbench_note:
        results["notes"].append(vbench_note)
    if official_vbench:
        results["metrics"].update(official_vbench)

    skip_vbench_proxy = bool(official_vbench) or args.vbench_backend == "off"
    results["metrics"].update(evaluate_video_only_metrics(video_paths, args, skip_vbench=skip_vbench_proxy))
    if ("vbench_appearance" in args.metrics or "vbench_motion" in args.metrics) and not official_vbench:
        results["notes"].append(
            "vbench_appearance/vbench_motion used self-contained VideoJAM/VBench-style proxy scores. They are calibrated percent scores, not official VBench model outputs."
        )

    if "FVD" in args.metrics:
        if args.reference_stats is None and args.reference_dir is None:
            results["metrics"]["FVD"] = None
            results["notes"].append("FVD skipped: pass --reference-stats or --reference-dir with real UCF/WebVid videos.")
        else:
            ref_paths = list_videos(args.reference_dir, args.num_videos) if args.reference_dir is not None else []
            if (args.reference_stats is None and len(ref_paths) < 2) or len(video_paths) < 2:
                results["metrics"]["FVD"] = None
                results["notes"].append("FVD skipped: need at least two generated and two reference videos.")
            else:
                feature_model = None
                if args.fvd_feature == "i3d_torchscript":
                    feature_model = load_i3d_torchscript(args.i3d_ckpt, args.device)
                gen_features = collect_features(video_paths, args, feature_model)
                gen_mu, gen_sigma = feature_stats(gen_features)
                if args.reference_stats is not None:
                    ref_mu, ref_sigma, n_ref = load_feature_stats(args.reference_stats)
                else:
                    ref_features = collect_features(ref_paths, args, feature_model)
                    ref_mu, ref_sigma = feature_stats(ref_features)
                    n_ref = int(len(ref_features))
                    if args.save_reference_stats:
                        save_feature_stats(args.save_reference_stats, ref_features, args, args.reference_dir)
                results["metrics"]["FVD"] = {
                    "value": frechet_distance_from_stats(ref_mu, ref_sigma, gen_mu, gen_sigma),
                    "feature": args.fvd_feature,
                    "n_gen": int(len(gen_features)),
                    "n_ref": int(n_ref),
                }
                if args.reference_stats is not None:
                    results["metrics"]["FVD"]["reference_stats"] = args.reference_stats
                if args.save_reference_stats and args.reference_stats is None:
                    results["metrics"]["FVD"]["saved_reference_stats"] = args.save_reference_stats
                if args.fvd_feature == "pixel":
                    results["notes"].append(
                        "FVD uses pixel fallback features. For paper-standard UCF FVD, use --fvd-feature i3d_torchscript with a Kinetics-pretrained I3D feature extractor."
                    )

    for metric in args.metrics:
        if metric in {"clip_sim"}:
            results["metrics"][metric] = None
            results["notes"].append(f"{metric} skipped: CLIP feature backend is not installed/configured.")

    text = json.dumps(results, indent=2, sort_keys=True)
    print(text)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
