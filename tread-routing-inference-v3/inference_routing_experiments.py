"""Batched, paired EDM inference for baseline and TREAD routing experiments.

The runner consumes a persistent JSON seed-class manifest. Reusing that same
file across baseline, every-step routing, and single-step routing guarantees
aligned starting noise and class labels.

Two save presets are provided:

* ``paired`` saves Xt latents, per-step model-predicted X0 latents, VAE-decoded
  X0 image tensors, routing masks, and final tensors in sharded ``.pt`` files.
* ``fid`` saves final PNG images only and keeps no intermediate tensors.
"""

import argparse
import hashlib
import json
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from autoencoder import SDVAE_EMA
from sampling.edm_routing_sampler import edm_sampler_with_routing


def load_seed_class_pairs(path, num_classes, start_index=0, limit=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    pairs = payload["pairs"] if isinstance(payload, dict) else payload

    normalized = []
    seen_ids = set()
    for position, pair in enumerate(pairs):
        sample_id = int(pair.get("sample_id", position))
        seed = int(pair["seed"])
        class_idx = int(pair["class_idx"])
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in seed manifest: {sample_id}")
        if not 0 <= class_idx < num_classes:
            raise ValueError(
                f"class_idx {class_idx} is outside [0, {num_classes - 1}]"
            )
        seen_ids.add(sample_id)
        normalized.append(
            {"sample_id": sample_id, "seed": seed, "class_idx": class_idx}
        )

    selected = normalized[start_index:]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("The selected seed-class range is empty")
    return selected, hashlib.sha256(raw).hexdigest(), path


def load_config(repo_dir, overrides):
    with initialize_config_dir(
        version_base=None,
        config_dir=str((repo_dir / "configs").resolve()),
    ):
        return compose(config_name="config", overrides=["model=tread", *overrides])


def _strip_state_prefixes(state_dict):
    cleaned = {}
    for original_key, value in state_dict.items():
        key = original_key
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key.replace("._orig_mod.", ".")] = value
    return cleaned


def load_edm_network(cfg, checkpoint_path, device, state_key):
    raw_model = hydra.utils.instantiate(cfg.model.model).to(device)
    diffuser = hydra.utils.instantiate(cfg.train.diffuser)
    net = diffuser.wrap_model_with_precond(raw_model).to(device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if state_key not in checkpoint:
        raise KeyError(
            f"Checkpoint has no {state_key!r}. Available keys: {list(checkpoint)}"
        )
    try:
        net.load_state_dict(checkpoint[state_key], strict=True)
    except RuntimeError:
        net.load_state_dict(
            _strip_state_prefixes(checkpoint[state_key]), strict=True
        )
    net.eval()
    return net


def make_initial_latents(pairs, cfg, device):
    sample_shape = (
        int(cfg.dataset.num_channels),
        int(cfg.dataset.resolution),
        int(cfg.dataset.resolution),
    )
    latents = []
    for pair in pairs:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(pair["seed"])
        latents.append(
            torch.randn(sample_shape, device=device, generator=generator)
        )
    labels = torch.tensor(
        [pair["class_idx"] for pair in pairs],
        device=device,
        dtype=torch.long,
    )
    return torch.stack(latents, dim=0), labels


def make_mask_sample_seeds(pairs, mask_seed):
    modulus = 2**63 - 1
    return [
        (
            int(mask_seed)
            + int(pair["seed"]) * 6364136223846793005
            + int(pair["class_idx"]) * 1442695040888963407
        )
        % modulus
        for pair in pairs
    ]


def resolve_save_policy(args):
    if args.save_mode == "paired":
        return {
            "xt": True,
            "x0_latents": True,
            "x0_images": True,
            "routing_masks": True,
            "final_latents": True,
            "final_images_tensor": True,
            "final_png": False,
        }
    if args.save_mode == "fid":
        return {
            "xt": False,
            "x0_latents": False,
            "x0_images": False,
            "routing_masks": False,
            "final_latents": False,
            "final_images_tensor": False,
            "final_png": True,
        }
    policy = {
        "xt": args.save_xt,
        "x0_latents": args.save_x0_latents,
        "x0_images": args.save_x0_images,
        "routing_masks": args.save_routing_masks,
        "final_latents": args.save_final_latents,
        "final_images_tensor": args.save_final_images_tensor,
        "final_png": args.save_final_png,
    }
    if not any(policy.values()):
        raise ValueError("Custom save mode requires at least one --save-* option")
    return policy


def experiment_routing_config(args):
    if args.experiment == "baseline":
        return None, 0.0
    if not 0.0 < args.mask_ratio < 1.0:
        raise ValueError("Routed experiments require --mask-ratio in (0, 1)")
    if args.experiment == "every-step":
        return "all", args.mask_ratio
    if args.routing_step is None:
        raise ValueError("single-step experiments require --routing-step")
    if not 0 <= args.routing_step < args.num_steps:
        raise ValueError(
            f"routing_step must be in [0, {args.num_steps - 1}]"
        )
    return int(args.routing_step), args.mask_ratio


@torch.no_grad()
def decode_latents_to_uint8(vae, latents, decode_batch_size):
    """Decode NCHW latents and return CPU uint8 tensors in NCHW format."""
    outputs = []
    for start in range(0, latents.shape[0], decode_batch_size):
        decoded = vae.decode(latents[start : start + decode_batch_size].float())
        decoded = decoded.detach().cpu()
        if decoded.ndim != 4:
            raise ValueError(f"Expected decoded image batch, got shape {decoded.shape}")
        if decoded.shape[-1] in (1, 3, 4):
            decoded = decoded.permute(0, 3, 1, 2).contiguous()
        outputs.append(decoded.to(torch.uint8))
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def decode_x0_predictions(vae, x0_predictions, decode_batch_size):
    """Convert [T,B,C,H,W] X0 latents to CPU [B,T,3,H,W] uint8 tensors."""
    steps, batch = x0_predictions.shape[:2]
    flat = x0_predictions.reshape(steps * batch, *x0_predictions.shape[2:])
    decoded = decode_latents_to_uint8(vae, flat, decode_batch_size)
    decoded = decoded.reshape(steps, batch, *decoded.shape[1:])
    return decoded.permute(1, 0, 2, 3, 4).contiguous()


def save_png_batch(images, pairs, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for image, pair in zip(images, pairs):
        array = image.permute(1, 2, 0).numpy()
        path = directory / f"{pair['sample_id']:06d}.png"
        Image.fromarray(array, mode="RGB").save(path)


def batch_is_complete(output_dir, pairs, policy):
    start_id = pairs[0]["sample_id"]
    end_id = pairs[-1]["sample_id"]
    tensor_path = output_dir / "tensor_shards" / f"shard_{start_id:06d}_{end_id:06d}.pt"
    tensor_required = any(
        policy[key]
        for key in (
            "xt",
            "x0_latents",
            "x0_images",
            "routing_masks",
            "final_latents",
            "final_images_tensor",
        )
    )
    tensors_done = tensor_path.exists() if tensor_required else True
    pngs_done = (
        all((output_dir / "images" / f"{pair['sample_id']:06d}.png").exists() for pair in pairs)
        if policy["final_png"]
        else True
    )
    return tensors_done and pngs_done


def write_run_manifest(output_dir, manifest, resume):
    path = output_dir / "run_manifest.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                f"Existing run manifest at {path} does not match this invocation. "
                "Use a different output directory."
            )
        if not resume:
            raise FileExistsError(
                f"{path} already exists. Pass --resume or choose a new output directory."
            )
        return
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def save_tensor_shard(output_dir, pairs, result, policy, final_images, x0_images):
    payload = {
        "format": "tread-paired-inference-shard-v1",
        "sample_id": torch.tensor([pair["sample_id"] for pair in pairs]),
        "seed": torch.tensor([pair["seed"] for pair in pairs]),
        "class_idx": torch.tensor([pair["class_idx"] for pair in pairs]),
        "sigma_steps": result["sigma_steps"].detach().cpu(),
    }
    if policy["xt"]:
        payload["xt_trajectory"] = result["xt_trajectory"].permute(1, 0, 2, 3, 4).cpu()
    if policy["x0_latents"]:
        payload["x0_predictions"] = result["x0_predictions"].permute(1, 0, 2, 3, 4).cpu()
    if policy["x0_images"]:
        payload["x0_decoded_uint8"] = x0_images
    if policy["routing_masks"]:
        payload["routing_masks"] = result["routing_masks"]
    if policy["final_latents"]:
        payload["final_latents"] = result["sample"].detach().float().cpu()
    if policy["final_images_tensor"]:
        payload["final_decoded_uint8"] = final_images

    shard_dir = output_dir / "tensor_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    start_id = pairs[0]["sample_id"]
    end_id = pairs[-1]["sample_id"]
    torch.save(payload, shard_dir / f"shard_{start_id:06d}_{end_id:06d}.pt")


def run(args):
    if args.s_churn != 0:
        raise ValueError(
            "Paired inference currently requires --s-churn 0 so routing is the "
            "only per-step stochastic intervention."
        )

    repo_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(repo_dir, args.override)
    policy = resolve_save_policy(args)
    routing_steps, mask_ratio = experiment_routing_config(args)
    pairs, pair_sha256, pair_path = load_seed_class_pairs(
        args.seed_pairs,
        num_classes=int(cfg.dataset.num_classes),
        start_index=args.start_index,
        limit=args.limit,
    )

    manifest = {
        "format": "tread-paired-inference-run-v1",
        "experiment": args.experiment,
        "routing_steps": routing_steps,
        "mask_ratio": mask_ratio,
        "mask_ratio_definition": "fraction of tokens that skip the TREAD route",
        "step_definition": "0 is the first/highest-noise EDM generation step",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_state_key": args.state_key,
        "seed_pair_file": str(pair_path),
        "seed_pair_sha256": pair_sha256,
        "selected_sample_ids": [pairs[0]["sample_id"], pairs[-1]["sample_id"]],
        "selected_count": len(pairs),
        "num_steps": args.num_steps,
        "cfg_scale": args.cfg_scale,
        "S_churn": args.s_churn,
        "mask_seed": args.mask_seed,
        "batch_size": args.batch_size,
        "save_mode": args.save_mode,
        "save_policy": policy,
        "x0_record_definition": (
            "Heun corrector X0 at t_next for steps 0..T-2; current/final X0 "
            "for the final Euler-only step"
        ),
        "hydra_overrides": args.override,
    }
    write_run_manifest(output_dir, manifest, args.resume)

    net = load_edm_network(cfg, args.checkpoint, device, args.state_key)
    needs_vae = policy["x0_images"] or policy["final_images_tensor"] or policy["final_png"]
    vae = SDVAE_EMA().to(device).eval() if needs_vae else None

    needs_x0 = policy["x0_latents"] or policy["x0_images"]
    for batch_start in range(0, len(pairs), args.batch_size):
        batch_pairs = pairs[batch_start : batch_start + args.batch_size]
        if args.resume and batch_is_complete(output_dir, batch_pairs, policy):
            print(f"Skipping completed batch starting at sample {batch_pairs[0]['sample_id']}")
            continue

        latents, labels = make_initial_latents(batch_pairs, cfg, device)
        result = edm_sampler_with_routing(
            net,
            latents,
            labels,
            cfg_scale=args.cfg_scale,
            num_steps=args.num_steps,
            S_churn=args.s_churn,
            routing_steps=routing_steps,
            mask_ratio=mask_ratio,
            mask_seed=args.mask_seed,
            mask_sample_seeds=make_mask_sample_seeds(batch_pairs, args.mask_seed),
            record_xt_trajectory=policy["xt"],
            record_x0_predictions=needs_x0,
            record_routing_masks=policy["routing_masks"],
        )

        final_images = None
        if policy["final_images_tensor"] or policy["final_png"]:
            final_images = decode_latents_to_uint8(
                vae,
                result["sample"].float(),
                args.decode_batch_size,
            )

        x0_images = None
        if policy["x0_images"]:
            x0_images = decode_x0_predictions(
                vae,
                result["x0_predictions"],
                args.decode_batch_size,
            )

        tensor_required = any(
            policy[key]
            for key in (
                "xt",
                "x0_latents",
                "x0_images",
                "routing_masks",
                "final_latents",
                "final_images_tensor",
            )
        )
        if tensor_required:
            save_tensor_shard(
                output_dir,
                batch_pairs,
                result,
                policy,
                final_images,
                x0_images,
            )
        if policy["final_png"]:
            save_png_batch(final_images, batch_pairs, output_dir / "images")

        print(
            f"Completed samples {batch_pairs[0]['sample_id']}..{batch_pairs[-1]['sample_id']}"
        )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed-pairs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--experiment",
        choices=["baseline", "every-step", "single-step"],
        required=True,
    )
    parser.add_argument("--mask-ratio", type=float, default=0.5)
    parser.add_argument("--routing-step", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--decode-batch-size", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mask-seed", type=int, default=42)
    parser.add_argument("--cfg-scale", type=float, default=None)
    parser.add_argument("--s-churn", type=float, default=0.0)
    parser.add_argument(
        "--state-key",
        choices=["ema_state_dict", "model_state_dict"],
        default="ema_state_dict",
    )
    parser.add_argument(
        "--save-mode",
        choices=["paired", "fid", "custom"],
        default="paired",
    )
    parser.add_argument("--save-xt", action="store_true")
    parser.add_argument("--save-x0-latents", action="store_true")
    parser.add_argument("--save-x0-images", action="store_true")
    parser.add_argument("--save-routing-masks", action="store_true")
    parser.add_argument("--save-final-latents", action="store_true")
    parser.add_argument("--save-final-images-tensor", action="store_true")
    parser.add_argument("--save-final-png", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override, e.g. model.model.backbone_type=DiT-L/2",
    )
    return parser


if __name__ == "__main__":
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    run(build_parser().parse_args())
