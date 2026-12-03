"""Train the EUMP model with building height and fraction removed at every stage."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())
TASKS = ("pretrain", "lst", "precip", "traffic", "pm25")


def flow(value):
    return yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=100_000).strip()


def pipeline_overrides(task):
    """Hydra overrides shared by training, embedding export and annual evaluation."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    pretrain = task == "pretrain"
    base = ROOT / "configs/pipeline"
    profile = (base / CONFIG["pipeline"] / "pretrain.yaml" if pretrain
               else base / "eump_full/_shared/profile/swin_downstream.yaml")
    pipeline = yaml.safe_load(profile.read_text())["pipeline"]
    excluded = set(CONFIG["excluded_sources"])
    sources = pipeline["inputs"]["sources"]
    if not excluded.issubset(sources):
        raise ValueError(f"Expected excluded sources in {profile}")
    overrides = [f"pipeline={CONFIG['pipeline']}/{task}", f"data={CONFIG['data']}",
                 f"experiment.group={CONFIG['group']}",
                 "pipeline.inputs.sources=" + flow([s for s in sources if s not in excluded])]
    if pretrain:
        loss_key = "pipeline.targets.input_reconstruction.source_losses"
        targets = pipeline["targets"]["crop_scalar"]
        overrides.append("pipeline.targets.crop_scalar=" + flow([t for t in targets if t["source"] not in excluded]))
    else:
        loss_key = "pipeline.normalization.source_stats_overrides"
    overrides.extend(f"~{loss_key}.{source}" for source in sorted(excluded))
    return overrides


def cv_config(task):
    base = ROOT / f"configs/run/eump_full/{task}_cv.yaml"
    spec = next(iter(yaml.safe_load(base.read_text()).values()))
    options = CONFIG["cv"]
    head, = [m for m in spec["models"] if m["name"] == options["head"]]
    head["batch_size"] = options["head_batch_size"][task]
    spec.update(models=[head], folds=options["folds"], fold_seed=options["seed"],
                experiment_group=CONFIG["group"], run_name=f"{task}_cv_seed{options['seed']}",
                fold_manifest_dir=str(OUT / "work" / f"{task}_folds"),
                embedding_cache_dir=str(OUT / "work" / "embeddings"))
    spec["embedding"].update(model_name=f"{CONFIG['group']}/pretrain",
                             batch_size=options["embedding_batch_size"],
                             overrides=pipeline_overrides("pretrain")[4:])
    return spec


def launch(stage, dry_run):
    env = os.environ.copy()
    gpu = env.get("GPU") or env.get("CUDA_VISIBLE_DEVICES") or "0"
    env.update(GPU=gpu, NPROC=str(len(gpu.split(","))), CUDA_VISIBLE_DEVICES=gpu,
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))),
               EUMP_TORCH_SHARING_STRATEGY="file_system")
    if stage in ("traffic", "pm25"):
        spec = cv_config(stage)
        generated = OUT / "work" / f"{stage}_cv.yaml"
        # The CV reader forwards its Hydra arguments to both the downstream target loader
        # and the MAE embedding exporter. Only the encoder needs reconstruction targets.
        args = pipeline_overrides(stage)[1:4]
        cmd = [sys.executable, "script/experiments/run_city_scalar_cv.py", "--config", str(generated), *args]
        if not dry_run:
            generated.parent.mkdir(parents=True, exist_ok=True)
            generated.write_text(yaml.safe_dump(spec, sort_keys=False))
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={env['NPROC']}", "main/train_eump.py", *pipeline_overrides(stage)]
        if stage == "pretrain":
            cmd.extend(f"reconstruct.{key}={value}" for key, value in CONFIG["pretrain"].items())
    print(shlex.join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *TASKS))
    parser.add_argument("--dry-run", action="store_true", help="Print stage commands without starting training.")
    args = parser.parse_args()
    for stage in (TASKS if args.stage == "all" else [args.stage]):
        launch(stage, args.dry_run)


if __name__ == "__main__":
    main()
