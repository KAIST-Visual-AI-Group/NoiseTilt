from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm

from methods import sample_noisetilt
from models import build_model
from rewards import build_reward, reward_choices
from whitening import validate_whitening_config


ROOT = Path(__file__).resolve().parent;
DATASETS = {
    "animals": ROOT / "datasets" / "animal_prompts.txt",
};


def read_prompts(path: Path, max_prompts: int | None) -> list[str]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text());
        if not isinstance(raw, list):
            raise ValueError(f"{path} must contain a JSON list");
        names = [str(item).strip() for item in raw if str(item).strip()];
    else:
        names = [
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ];
    prompts = names;
    if max_prompts is not None:
        prompts = prompts[:max_prompts];
    if not prompts:
        raise ValueError(f"no prompts found in {path}");
    return prompts;


def save_image(image: torch.Tensor, path: Path) -> None:
    to_pil_image(image[0].detach().cpu().clamp(0, 1)).save(path);


def parse_names(raw: str) -> list[str]:
    names: list[str] = [];
    for name in raw.split(","):
        name = name.strip().lower();
        if name and name not in names:
            names.append(name);
    return names;


def dataset_path(name: str, prompt_file: Path | None) -> Path:
    if prompt_file is not None:
        return prompt_file;
    if name not in DATASETS:
        choices = ", ".join(sorted(DATASETS));
        raise ValueError(f"unknown dataset '{name}'. Available datasets: {choices}");
    return DATASETS[name];


def json_value(value: object) -> object:
    return str(value) if isinstance(value, Path) else value;


def save_config(
    args: argparse.Namespace,
    path: Path,
    prompt_path: Path,
    eval_rewards: list[str],
    whitening_config: dict | None,
) -> None:
    config = {key: json_value(value) for key, value in vars(args).items()};
    config["prompt_path"] = str(prompt_path);
    config["eval_rewards"] = eval_rewards;
    if whitening_config is not None:
        config["whitening_config_values"] = whitening_config;
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n");


def parse_pairs(name: str, raw: str | None) -> list[tuple[int, int]] | None:
    if raw is None:
        return None;
    pairs = [];
    for item in raw.split(","):
        item = item.strip();
        if not item:
            raise ValueError(f"{name} must use comma-separated HxW pairs, for example 2x2,8x8");
        parts = item.strip().lower().replace("×", "x").split("x");
        if len(parts) != 2:
            raise ValueError(f"{name} expects HxW pairs, got '{item}'. Example: 2x2,8x8");
        try:
            h, w = int(parts[0]), int(parts[1]);
        except ValueError as exc:
            raise ValueError(f"{name} expects integer HxW pairs, got '{item}'") from exc;
        if h < 1 or w < 1:
            raise ValueError(f"{name} tile sizes must be positive, got '{item}'");
        pairs.append((h, w));
    if not pairs:
        raise ValueError(f"{name} must be non-empty");
    return pairs;


def parse_ints(name: str, raw: str | None) -> list[int] | None:
    if raw is None:
        return None;
    values = [];
    for item in raw.split(","):
        item = item.strip();
        if not item:
            raise ValueError(f"{name} must use comma-separated positive integers, for example 32,8");
        try:
            value = int(item);
        except ValueError as exc:
            raise ValueError(f"{name} expects integers, got '{item}'") from exc;
        if value < 1:
            raise ValueError(f"{name} values must be positive, got {value}");
        values.append(value);
    return values;


def whitening_config_from_args(args: argparse.Namespace) -> dict | None:
    config = {
        key: value
        for key, value in {
            "band": parse_pairs("--whitening-band", args.whitening_band),
            "mvar": parse_pairs("--whitening-mvar", args.whitening_mvar),
            "hada": parse_pairs("--whitening-hada", args.whitening_hada),
            "mix": parse_ints("--whitening-mix", args.whitening_mix),
        }.items()
        if value is not None
    };
    return config or None;


def save_summary(rows: list[dict[str, float | int | str]], metrics: list[str], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "num_prompts"]);
        writer.writeheader();
        for metric in metrics:
            values = [float(row[metric]) for row in rows];
            mean = sum(values) / len(values);
            var = sum((value - mean) ** 2 for value in values) / len(values);
            writer.writerow(
                {
                    "metric": metric,
                    "mean": mean,
                    "std": var**0.5,
                    "num_prompts": len(values),
                }
            );


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace, eval_rewards: list[str]) -> None:
    if args.max_prompts is not None and args.max_prompts < 1:
        parser.error("--max-prompts must be at least 1");
    if args.num_samples < 1:
        parser.error("--num-samples must be at least 1");
    if args.num_steps < 1:
        parser.error("--num-steps must be at least 1");
    if args.g_coeff < 0:
        parser.error("--g-coeff must be non-negative");
    if not 0.0 <= args.rho <= 1.0:
        parser.error("--rho must be in [0, 1]");
    if args.height < 1 or args.width < 1:
        parser.error("--height and --width must be positive");
    if not 0.0 < args.whitening_alpha < 1.0:
        parser.error("--whitening-alpha must be in (0, 1)");

    available = set(reward_choices());
    requested = [args.target_reward.lower(), *eval_rewards];
    unknown = [name for name in requested if name not in available];
    if unknown:
        choices = ", ".join(sorted(available));
        parser.error(f"unknown reward '{unknown[0]}'. Available rewards: {choices}");


def main() -> None:
    parser = argparse.ArgumentParser();
    parser.add_argument("--dataset", default="animals");
    parser.add_argument("--prompt-file", type=Path, default=None);
    parser.add_argument("--max-prompts", type=int, default=45);
    parser.add_argument("--seed", type=int, default=1948);
    parser.add_argument("--model", default="flux");
    parser.add_argument("--variant", default="schnell");
    parser.add_argument("--model-id", default=None);
    parser.add_argument("--target-reward", default="aesthetic");
    parser.add_argument("--eval-rewards", default="pickscore");
    parser.add_argument("--num-samples", type=int, default=20);
    parser.add_argument("--num-steps", type=int, default=25);
    parser.add_argument("--g-coeff", type=float, default=0.2);
    parser.add_argument("--g-exp", type=float, default=1.0);
    parser.add_argument("--rho", type=float, default=0.3);
    parser.add_argument("--height", type=int, default=512);
    parser.add_argument("--width", type=int, default=512);
    parser.add_argument("--device", default="cuda");
    parser.add_argument("--guidance", type=float, default=1.0);
    parser.add_argument("--whitening-alpha", type=float, default=1e-4);
    parser.add_argument("--whitening-band", default=None);
    parser.add_argument("--whitening-mvar", default=None);
    parser.add_argument("--whitening-hada", default=None);
    parser.add_argument("--whitening-mix", default=None);
    parser.add_argument("--fast-whitening", action="store_true");
    parser.add_argument("--outdir", type=Path, default=Path("outputs/noisetilt_animals"));
    parser.add_argument("--cache-dir", type=Path, default=None);
    parser.add_argument("--local-files-only", action="store_true");
    parser.add_argument("--save-images", action="store_true");
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing");
    parser.set_defaults(gradient_checkpointing=True);
    args = parser.parse_args();

    if args.cache_dir is not None:
        os.environ.setdefault("HF_HOME", str(args.cache_dir));
        os.environ.setdefault("HF_HUB_CACHE", str(args.cache_dir / "hub"));
        os.environ.setdefault("TRANSFORMERS_CACHE", str(args.cache_dir / "transformers"));

    eval_rewards = parse_names(args.eval_rewards);
    validate_args(parser, args, eval_rewards);
    try:
        whitening_config = whitening_config_from_args(args);
    except ValueError as exc:
        parser.error(str(exc));
    prompt_path = dataset_path(args.dataset, args.prompt_file);
    prompts = read_prompts(prompt_path, args.max_prompts);
    model = build_model(
        args.model,
        variant=args.variant,
        model_id=args.model_id,
        device=args.device,
        dtype=torch.bfloat16,
        height=args.height,
        width=args.width,
        enable_gradient_checkpointing=args.gradient_checkpointing,
        local_files_only=args.local_files_only,
        cache_dir=(args.cache_dir / "hub") if args.cache_dir is not None else None,
    );
    vae = getattr(getattr(model, "pipe", None), "vae", None);
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing();
    try:
        condition = model.prepare_prompt(prompts[0]);
        validate_whitening_config(
            condition.latent_shape,
            alpha=args.whitening_alpha,
            fast=args.fast_whitening,
            config=whitening_config,
        );
    except ValueError as exc:
        parser.error(str(exc));

    target_reward_name = args.target_reward.lower();
    target_reward = build_reward(
        target_reward_name,
        device=model.device,
        dtype=torch.float32,
        local_files_only=args.local_files_only,
        cache_dir=(args.cache_dir / "hub") if args.cache_dir is not None else None,
    );
    evaluators = {};
    for name in eval_rewards:
        evaluators[name] = target_reward if name == target_reward_name else build_reward(
            name,
            device=model.device,
            dtype=torch.float32,
            local_files_only=args.local_files_only,
            cache_dir=(args.cache_dir / "hub") if args.cache_dir is not None else None,
        );

    args.outdir.mkdir(parents=True, exist_ok=True);
    save_config(args, args.outdir / "config.json", prompt_path, eval_rewards, whitening_config);
    rows: list[dict[str, float | int | str]] = [];
    for idx, prompt in enumerate(tqdm(prompts, desc="NoiseTilt")):
        image_path = args.outdir / f"{idx:03d}.png" if args.save_images else None;
        result = sample_noisetilt(
            flux=model,
            reward_model=target_reward,
            prompt=prompt,
            seed=args.seed + idx,
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            g_coeff=args.g_coeff,
            g_exp=args.g_exp,
            rho=args.rho,
            guidance=args.guidance,
            whitening_alpha=args.whitening_alpha,
            fast_whitening=args.fast_whitening,
            whitening_config=whitening_config,
        );
        row = {
            "idx": idx,
            "prompt": prompt,
            "seed": args.seed + idx,
            "best_sample": int(result["best_sample"]),
            "target_reward": float(result["target_reward"]),
            "seconds": float(result["seconds"]),
        };
        for name, evaluator in evaluators.items():
            row[name] = float(evaluator(result["image"], prompt).mean().item());
        if image_path is not None:
            save_image(result["image"], image_path);
        rows.append(row);
        if model.device.type == "cuda":
            torch.cuda.empty_cache();

    csv_path = args.outdir / "results.csv";
    fieldnames = ["idx", "prompt", "seed", "best_sample", "target_reward"];
    fieldnames.extend(eval_rewards);
    fieldnames.append("seconds");
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames);
        writer.writeheader();
        writer.writerows(rows);
    summary_path = args.outdir / "summary.csv";
    save_summary(rows, ["target_reward", *eval_rewards, "seconds"], summary_path);
    print(f"saved {csv_path}");
    print(f"saved {args.outdir / 'config.json'}");
    print(f"saved {summary_path}");
    for metric in ["target_reward", *eval_rewards]:
        mean_score = sum(float(row[metric]) for row in rows) / len(rows);
        print(f"mean {metric} over {len(rows)} prompts: {mean_score:.4f}");


if __name__ == "__main__":
    main();
