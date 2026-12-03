#!/usr/bin/env python
"""Collect held-out observed and predicted values for the 12 Fig. 2 scatter panels.

Run from the repository root with the processed data and model checkpoints.
LST uses city-mask means. The scalar tasks use one point per valid city-year.
TCI and PM2.5 use the fixed city split and the fig2_fixed_split experiment.
Use --refresh-fixed to replace only those six cells in an existing figure archive.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from experiments.fig2_fixed_split import run as fixed
from urban_embedding.core.reproducibility import set_reproducible
from urban_embedding.training.eump.registry import RuntimeContext, resolve_evaluation_runtime
from urban_embedding.training.evaluation import normalize_evaluation_config
from urban_embedding.training.regression_metrics import (
    raster_city_mean_metric_tensors,
    scalar_metric_tensors,
)

CONFIG_DIR = REPO_ROOT / "configs"


# --------------------------------------------------------------------------- #
# Grid specification
# --------------------------------------------------------------------------- #

TASKS = ("lst", "precip", "tci", "pm25")
MODELS = ("eump", "eump_e2e", "hand")

# Display names baked into the data file (fig2_v1.py reads these back).
TASK_LABELS = {"lst": "LST", "precip": "Precip", "tci": "TCI", "pm25": "PM2.5"}
FIXED_MODELS = {"eump": "eump", "eump_e2e": "supervised_nn", "hand": "hand"}
MODEL_LABELS = {key: fixed.MODEL_LABELS[name] for key, name in FIXED_MODELS.items()}
FIXED_TASKS = {"tci": "traffic", "pm25": "pm25"}


@dataclass(frozen=True, slots=True)
class CellSpec:
    task: str
    model: str
    path: str
    pipeline: str | None = None
    model_name: str = ""
    encoder_model_name: str | None = None


def build_grid() -> dict[tuple[str, str], CellSpec]:
    grid: dict[tuple[str, str], CellSpec] = {}

    # ---- LST raster / Precip scalar downstream ---------------------------- #
    grid[("lst", "eump")] = CellSpec(
        task="lst", model="eump", path="raster_downstream",
        pipeline="eump_full/mae_v3/lst",
        model_name="eump_full_mae_v3/lst",
        encoder_model_name="eump_full_mae_v3/pretrain",
    )
    grid[("lst", "eump_e2e")] = CellSpec(
        task="lst", model="eump_e2e", path="raster_downstream",
        pipeline="eump_full/mae_v3_one_stage/lst",
        model_name="eump_ablation_v2_one_stage_swin_l_unfrozen/lst",
    )
    grid[("lst", "hand")] = CellSpec(
        task="lst", model="hand", path="scalar_mlp",
        pipeline="eump_full/scalar_mlp/lst",
        model_name="eump_scalar_mlp/mlp_lst",
    )

    grid[("precip", "eump")] = CellSpec(
        task="precip", model="eump", path="scalar_downstream",
        pipeline="eump_full/mae_v3/precip",
        model_name="eump_full_mae_v3/precip",
        encoder_model_name="eump_full_mae_v3/pretrain",
    )
    grid[("precip", "eump_e2e")] = CellSpec(
        task="precip", model="eump_e2e", path="scalar_downstream",
        pipeline="eump_full/mae_v3_one_stage/precip",
        model_name="eump_ablation_v2_one_stage_swin_l_unfrozen/precip",
    )
    grid[("precip", "hand")] = CellSpec(
        task="precip", model="hand", path="scalar_mlp",
        pipeline="eump_full/scalar_mlp/precip",
        model_name="eump_scalar_mlp/mlp_precip",
    )

    for task in FIXED_TASKS:
        for model in MODELS:
            grid[task, model] = CellSpec(task=task, model=model, path="fixed_city_scalar")
    return grid


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

class _Logger:
    def info(self, *a, **k):
        return None

    def warning(self, *a, **k):
        print("WARN:", *a, file=sys.stderr)


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _compose_eval_cfg(
    *,
    pipeline: str,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Compose the ``evaluate`` config for a pipeline, mutate the raw container,
    then normalize.

    ``experiment.downstream/reconstruct/model_name/scratch_backbone`` are NOT
    set here -- ``normalize_evaluation_config`` infers them from ``pipeline.kind``
    and from ``experiment.group``/``experiment.name``. Setting them via hydra
    overrides fails because the composed ``experiment`` struct lacks those keys.
    """
    from omegaconf import OmegaConf

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="evaluate", overrides=[f"pipeline={pipeline}"])
    container = OmegaConf.to_container(cfg, resolve=True)
    if mutate is not None:
        mutate(container)
    return normalize_evaluation_config(container)


def _split_group_name(model_name: str) -> tuple[str, str]:
    group, _, name = model_name.partition("/")
    return group, name


def _metrics_from_arrays(y: np.ndarray, yhat: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, dtype=np.float64).ravel()
    yhat = np.asarray(yhat, dtype=np.float64).ravel()
    n = int(min(y.size, yhat.size))
    y, yhat = y[:n], yhat[:n]
    resid = yhat - y
    rmse = float(np.sqrt(np.mean(resid ** 2))) if n else float("nan")
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) if n else 0.0
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"count": n, "rmse": rmse, "r2": r2}


# --------------------------------------------------------------------------- #
# Capture loops (one per inference path)
# --------------------------------------------------------------------------- #

def _capture_swin_downstream(evaluator) -> tuple[np.ndarray, np.ndarray]:
    """Run the swin downstream model and return (y, yhat) in physical units.

    Raster targets -> one point per city (city-mean). Scalar targets -> per sample.
    """
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    schema = evaluator.target_schema
    is_raster = evaluator.target_kind == "raster"
    loader = evaluator._selected_loader()
    evaluator.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(evaluator.device)
            raster_pred, scalar_pred = evaluator.model(batch.raster_inputs, batch.scalar_inputs)
            if is_raster:
                prediction = raster_pred[schema.name]
                block = batch.raster_targets[schema.name]
                mp = evaluator._metric_tensor(prediction)
                mt = evaluator._metric_tensor(block.data)
                p, t = raster_city_mean_metric_tensors(
                    prediction=mp, target=mt,
                    valid_mask=block.valid_mask, city_mask=batch.city_mask,
                    mask_strategy=schema.spec.mask,
                )
            else:
                prediction = scalar_pred[schema.name]
                block = batch.scalar_targets[schema.name]
                mp = evaluator._metric_tensor(prediction)
                mt = evaluator._metric_tensor(block.data)
                p, t = scalar_metric_tensors(
                    prediction=mp, target=mt,
                    valid_mask=block.valid_mask, mask_strategy=schema.spec.mask,
                )
            if p.numel():
                preds.append(p.detach().cpu().numpy().ravel())
                targets.append(t.detach().cpu().numpy().ravel())
    if not preds:
        raise RuntimeError("swin downstream capture produced no samples")
    return np.concatenate(targets), np.concatenate(preds)


def _capture_scalar_mlp(evaluator) -> tuple[np.ndarray, np.ndarray]:
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    loader = evaluator._selected_loader()
    evaluator.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(evaluator.device)
            prediction = evaluator._physical_metric_tensor(evaluator.model(batch.features))
            target = evaluator._physical_metric_tensor(batch.target)
            preds.append(prediction.detach().cpu().numpy().ravel())
            targets.append(target.detach().cpu().numpy().ravel())
    if not preds:
        raise RuntimeError("scalar mlp capture produced no samples")
    return np.concatenate(targets), np.concatenate(preds)


# --------------------------------------------------------------------------- #
# Per-cell runners
# --------------------------------------------------------------------------- #

def _run_swin_downstream_cell(spec: CellSpec) -> tuple[np.ndarray, np.ndarray, dict]:
    model_name = spec.model_name
    group, name = _split_group_name(model_name)

    def mutate(cfg: dict[str, Any]) -> None:
        exp = cfg.setdefault("experiment", {})
        exp["group"] = group
        exp["name"] = name
        ev = cfg.setdefault("evaluation", {})
        ev["split"] = "test"
        ev["metric_scale"] = "physical"
        ev["checkpoint_source"] = "best_model"
        ev["save_json"] = False
        down = cfg.setdefault("downstream", {})
        # one-stage pipeline configs already set encoder_source=swin_pretrained /
        # freeze_encoder=false; only the two-stage frozen cells need the encoder dir.
        if spec.encoder_model_name is not None:
            down["encoder_model_name"] = spec.encoder_model_name

    cfg = _compose_eval_cfg(pipeline=spec.pipeline, mutate=mutate)
    set_reproducible(int(cfg["experiment"]["random_seed"]))
    context = RuntimeContext(
        logger=_Logger(), device=_device(), local_rank=0, world_size=1,
        log_dir=str(REPO_ROOT / "log" / "fig2_collect"),
        random_seed=int(cfg["experiment"]["random_seed"]),
    )
    runtime = resolve_evaluation_runtime(cfg)
    evaluator = runtime.evaluator_factory(cfg, context)
    y, yhat = _capture_swin_downstream(evaluator)
    meta = {"model_name": model_name, "checkpoint_path": evaluator.checkpoint_path,
            "target": evaluator.target_schema.name, "target_kind": evaluator.target_kind}
    return y, yhat, meta


def _run_scalar_mlp_cell(spec: CellSpec) -> tuple[np.ndarray, np.ndarray, dict]:
    model_name = spec.model_name
    group, name = _split_group_name(model_name)

    def mutate(cfg: dict[str, Any]) -> None:
        exp = cfg.setdefault("experiment", {})
        exp["group"] = group
        exp["name"] = name
        ev = cfg.setdefault("evaluation", {})
        ev["split"] = "test"
        ev["metric_scale"] = "physical"
        ev["checkpoint_source"] = "best_model"
        ev["save_json"] = False

    cfg = _compose_eval_cfg(pipeline=spec.pipeline, mutate=mutate)
    set_reproducible(int(cfg["experiment"]["random_seed"]))
    context = RuntimeContext(
        logger=_Logger(), device=_device(), local_rank=0, world_size=1,
        log_dir=str(REPO_ROOT / "log" / "fig2_collect"),
        random_seed=int(cfg["experiment"]["random_seed"]),
    )
    runtime = resolve_evaluation_runtime(cfg)
    evaluator = runtime.evaluator_factory(cfg, context)
    y, yhat = _capture_scalar_mlp(evaluator)
    meta = {"model_name": model_name, "checkpoint_path": evaluator.checkpoint_path,
            "target": evaluator.target_schema.name, "target_kind": "city_scalar"}
    return y, yhat, meta


def run_cell(spec: CellSpec) -> dict[str, Any]:
    identifiers = {}
    if spec.path == "fixed_city_scalar":
        method, task = FIXED_MODELS[spec.model], FIXED_TASKS[spec.task]
        frame, checkpoint = fixed.run(method, task)
        y = frame.observed.to_numpy(dtype=np.float32)
        yhat = frame.predicted.to_numpy(dtype=np.float32)
        identifiers = {"scene_id": frame.scene_id.to_numpy(dtype=np.int64),
                       "year": frame.year.to_numpy(dtype=np.int32)}
        meta = {"model_name": f"{fixed.GROUP}/{method}/{task}",
                "checkpoint_path": str(checkpoint.relative_to(REPO_ROOT)), "target_kind": "city_scalar",
                "target": "Traffic" if task == "traffic" else "PM25_mean",
                "split_manifest": str(fixed.SPLIT), "selection": "validation_loss"}
    elif spec.path == "scalar_mlp":
        y, yhat, meta = _run_scalar_mlp_cell(spec)
    else:
        y, yhat, meta = _run_swin_downstream_cell(spec)

    meta.update(task=spec.task, model=spec.model, task_label=TASK_LABELS[spec.task],
                model_label=MODEL_LABELS[spec.model], path=spec.path, fold=None, **_metrics_from_arrays(y, yhat))
    return {"y": y.astype(np.float32), "yhat": yhat.astype(np.float32), **identifiers, "meta": meta}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect fig2 scatter data.")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().with_name("fig2_data.npz"))
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--refresh-fixed", action="store_true",
                           help="Refresh TCI and PM2.5 in an existing complete --output archive.")
    selection.add_argument("--cells", default=None,
                   help="Comma-separated task:model subset, e.g. 'lst:eump,pm25:hand'. Default: all 12.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    grid = build_grid()

    if args.cells:
        selected = []
        for token in args.cells.split(","):
            task, model = token.strip().split(":")
            selected.append((task, model))
    elif args.refresh_fixed:
        selected = [(t, m) for t in FIXED_TASKS for m in MODELS]
    else:
        selected = [(t, m) for t in TASKS for m in MODELS]

    arrays: dict[str, np.ndarray] = {}
    metas: list[dict[str, Any]] = []
    if args.refresh_fixed:
        with np.load(args.output, allow_pickle=False) as previous:
            retained = [m for m in json.loads(str(previous["meta_json"])) if m["task"] not in FIXED_TASKS]
            expected = {(t, m) for t in TASKS if t not in FIXED_TASKS for m in MODELS}
            if {(m["task"], m["model"]) for m in retained} != expected or len(retained) != len(expected):
                raise ValueError("The archive must contain the six LST and Precip panels.")
            for m in retained:
                m["model_label"] = MODEL_LABELS[m["model"]]
                prefix = f"{m['task']}__{m['model']}__"
                arrays.update({key: previous[key] for key in previous.files if key.startswith(prefix)})
            metas.extend(retained)
    for task, model in selected:
        spec = grid[(task, model)]
        print(f"[fig2] collecting task={task} model={model} path={spec.path} ...", flush=True)
        result = run_cell(spec)
        key = f"{task}__{model}"
        arrays.update({f"{key}__{name}": value for name, value in result.items() if name != "meta"})
        metas.append(result["meta"])
        m = result["meta"]
        print(f"   -> n={m['count']} r2={m['r2']:.4f} rmse={m['rmse']:.4f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # meta stored as a JSON unicode string array (no pickle) -> release-safe.
    for task in FIXED_TASKS:
        cells = [f"{task}__{model}" for model in MODELS if f"{task}__{model}__y" in arrays]
        for cell in cells[1:]:
            for dimension in ("scene_id", "year"):
                np.testing.assert_array_equal(arrays[f"{cells[0]}__{dimension}"], arrays[f"{cell}__{dimension}"])
            # PM2.5 inverse normalization differs slightly between NumPy and torch.
            np.testing.assert_allclose(arrays[f"{cells[0]}__y"], arrays[f"{cell}__y"], atol=1e-5, rtol=1e-6)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        staged = Path(staging) / "cells.npz"
        np.savez_compressed(
            staged, meta_json=np.array(json.dumps(metas)), tasks=np.array(TASKS), models=np.array(MODELS),
            task_labels=np.array([TASK_LABELS[t] for t in TASKS]),
            model_labels=np.array([MODEL_LABELS[m] for m in MODELS]), **arrays,
        )
        if args.output.exists():
            staged.chmod(args.output.stat().st_mode & 0o777)
        staged.replace(args.output)
    print(f"[fig2] saved {args.output} ({len(metas)} cells)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
