"""Train or replay a Fig. 2 city-scalar model using the fixed seed-42 split."""
import argparse
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from experiments.fig2_fixed_split import embedding
from script.experiments import run_city_scalar_cv as cv
from urban_embedding.training.distributed import get_model
from urban_embedding.training.eump.city_scalar_mlp import cache
from urban_embedding.training.eump.registry import RuntimeContext, resolve_evaluation_runtime, resolve_training_runtime
from urban_embedding.training.evaluation import normalize_evaluation_config
from urban_embedding.training.runner import run_training

MODEL_LABELS = {"eump": "EUMP", "supervised_nn": "Supervised NN", "hand": "Hand"}
GROUP = "fig2_fixed_split"
CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
SPLIT = Path(CONFIG["split_manifest"])


def configuration(method, task, group):
    model = CONFIG["models"][method]
    cfg = cv.compose_runtime_config(
        pipeline=f"eump_full/{model['pipeline']}/{task}",
        overrides=[
            f"data={CONFIG['data_profile']}",
            f"data.split_manifest_path={SPLIT}",
            f"data.runtime_split_manifest_path={SPLIT}",
            f"experiment.random_seed={CONFIG['seed']}",
            *model["overrides"],
            *model.get("tasks", {}).get(task, []),
        ],
    )
    cfg["experiment"].update(group=group, name=f"{method}/{task}", model_name=f"{group}/{method}/{task}")
    return cfg


def context(cfg, device, output):
    return RuntimeContext(logger=logging.getLogger("fig2"), device=device, local_rank=0, world_size=1,
                          log_dir=str(output), random_seed=cfg["experiment"]["random_seed"])


def train_hand(cfg, path):
    """Select the first minimum validation MAE, weighting every city-year equally."""
    with tempfile.TemporaryDirectory() as directory:
        rendezvous = (Path(directory).resolve() / "gloo").as_uri()
        torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=0, world_size=1)
        try:
            trainer = resolve_training_runtime(cfg).trainer_factory(cfg, context(cfg, torch.device("cpu"), path.parent))
            fit_hand(trainer, path)
        finally:
            torch.distributed.destroy_process_group()


def fit_hand(trainer, path):
    val = trainer.val_dl.dataset
    history, best = [], math.inf
    for epoch in range(1, trainer.n_epochs + 1):
        log = trainer.train_epoch(epoch)
        trainer.model.eval()
        with torch.inference_mode():
            pred = torch.cat([trainer.model(x) for x in val.features.split(trainer.batch_size)])
            loss = (pred.double() - val.targets.double()).abs().mean().item()
        history.append(dict(epoch=epoch, training_batch_mean_loss=float(log["loss/total"]), val_mae_processed=loss))
        if loss < best:
            best = loss
            torch.save(get_model(trainer.model).state_dict(), path)
    pd.DataFrame(history).to_csv(path.parent / "training_history.csv", index=False)


def hand_predictions(e):
    meta = e.cache_metadata
    joined = cache.join_city_scalar_caches(cache.load_city_scalar_feature_cache(meta["feature_cache"]),
                                           cache.load_city_scalar_target_cache(meta["target_cache"]))
    keep = joined.split_ids == cache.SPLIT_NAME_TO_ID["test"]
    ds = e.test_dl.dataset
    np.testing.assert_array_equal(ds.features.numpy(), joined.features[keep])
    np.testing.assert_array_equal(ds.targets.numpy(), joined.targets[keep])
    pred = torch.cat([e.model(x) for x in ds.features.split(e.test_dl.batch_size)])
    return pd.DataFrame(dict(scene_id=joined.scene_ids[keep].astype(int), year=joined.years[keep],
                             observed=e._physical_metric_tensor(ds.targets).flatten().tolist(),
                             predicted=e._physical_metric_tensor(pred).flatten().tolist()))


def swin_predictions(e):
    rows = []
    target = e.target_schema.name
    for batch in e.test_dl:
        batch = batch.to(e.device)
        block = batch.scalar_targets[target]
        valid = block.valid_mask.flatten().bool()
        if not valid.any():
            continue
        _, outputs = e.model(batch.raster_inputs, batch.scalar_inputs)
        obs = e._metric_tensor(block.data).flatten()[valid].tolist()
        pred = e._metric_tensor(outputs[target]).flatten()[valid].tolist()
        ids = valid.nonzero().flatten().tolist()
        for i, y, yhat in zip(ids, obs, pred, strict=True):
            rows.append((int(batch.meta[i]["scene_id"]), int(batch.meta[i]["year"]), y, yhat))
    return pd.DataFrame(rows, columns=["scene_id", "year", "observed", "predicted"])


def run(method, task, *, train=False, group=GROUP):
    cfg = configuration(method, task, group)
    output = ROOT / "model" / cfg["experiment"]["model_name"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / cfg["downstream"]["save_file"]
    cv.set_reproducible(cfg["experiment"]["random_seed"])
    if method == "eump":
        torch.set_num_threads(1)
        rows, target = embedding.embedding_rows(task, cfg, output, data_profile=CONFIG["data_profile"])
        if train:
            embedding.train_head(rows, target, cfg, path)
        frame = embedding.predictions(rows, target, cfg, path)
    else:
        if method == "hand":
            torch.set_num_threads(1)
        if train:
            if method == "hand":
                train_hand(cfg, path)
            else:
                run_training(cfg, source="Fig. 2 fixed city split")
        device = torch.device("cuda:0" if method == "supervised_nn" and torch.cuda.is_available() else "cpu")
        cfg["evaluation"] = dict(split="test", metric_scale="physical", checkpoint_source="best_model", save_json=False)
        cfg["pipeline"]["num_workers"] = 0
        cfg = normalize_evaluation_config(cfg)
        e = resolve_evaluation_runtime(cfg).evaluator_factory(cfg, context(cfg, device, output))
        if Path(e.checkpoint_path).resolve() != path:
            raise ValueError(f"Expected {path}, loaded {e.checkpoint_path}")
        e.model.eval()
        with torch.inference_mode():
            frame = hand_predictions(e) if method == "hand" else swin_predictions(e)
    frame = frame.sort_values(["scene_id", "year"]).reset_index(drop=True)
    test_ids = set(map(int, json.loads((ROOT / SPLIT).read_text())["test_scene_ids"]))
    if (frame.empty or not set(frame.scene_id) <= test_ids or frame.duplicated(["scene_id","year"]).any()
            or not np.isfinite(frame[["observed","predicted"]]).all().all()):
        raise ValueError(f"Invalid held-out prediction rows for {method}/{task}")
    return frame, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--model", choices=MODEL_LABELS, required=True)
    parser.add_argument("--task", choices=["traffic", "pm25"], required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    frame, path = run(args.model, args.task, train=args.action == "train")
    directory = ROOT / "experiments" / GROUP / "outputs" / args.model / args.task
    directory.mkdir(parents=True, exist_ok=True)
    frame.astype({"observed": "float64", "predicted": "float64"}).to_csv(directory / "test_predictions.csv", index=False)
    scores = cv.regression_metrics(frame.predicted.to_numpy(), frame.observed.to_numpy())
    print(json.dumps(dict(model=MODEL_LABELS[args.model], checkpoint=str(path.relative_to(ROOT)), **scores), indent=2))


if __name__ == "__main__":
    main()
