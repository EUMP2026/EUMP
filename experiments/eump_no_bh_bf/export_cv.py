"""Replay the five validation-selected heads on each task's common held-out test cities."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from run import CONFIG, OUT, ROOT, cv_config, pipeline_overrides

sys.path.insert(0, str(ROOT))
from script.experiments import run_city_scalar_cv as cv


def inputs(task, route):
    pipeline = f"{CONFIG['pipeline']}/{task}"
    if route == "full":
        args = [f"data={CONFIG['data']}"]
        recipe = cv.load_city_scalar_cv_config(cv.CONFIG_DIR / "run/eump_full" / f"{task}_cv.yaml")
    else:
        args = pipeline_overrides(task)[1:4]
        recipe = cv_config(task)
    cfg = cv.compose_runtime_config(pipeline=pipeline, overrides=args)
    data = cfg["data"]
    embedding = dict(recipe["embedding"], cli_overrides=cv._embedding_cache_cli_overrides(args))
    store = Path(data["eump_root"])
    directory = Path(recipe.get("embedding_cache_dir") or store / "manifest/cache/swin_embeddings")
    path = cv.resolve_embedding_output_path(cfg=embedding, data_config=data, output_prefix=f"{task}_cv",
                                            cache_dir=directory)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        cv.ensure_embedding_cache(cfg=embedding, data_overrides=args, output_path=path,
                                  commands_log=OUT / "work/embedding_export.log", dry_run=False)
    with np.load(path, allow_pickle=False) as archive:
        channels = set(archive["raster_input_channel_names"].tolist())
        expected = set(CONFIG["excluded_sources"]) if route == "full" else set()
        if channels.intersection(CONFIG["excluded_sources"]) != expected:
            raise ValueError(f"Wrong input channels in {path}: {channels}")
    manifest = Path(data["split_manifest_path"])
    fixed = cv.FoldSpec(index=0, path=manifest, train_scene_ids=(), val_scene_ids=(), test_scene_ids=())
    rows, target = cv.load_city_scalar_rows_for_fold(data_config=data, pipeline_config=cfg["pipeline"],
                      fold=fixed, embedding_table=cv.load_embedding_table(path),
                      random_seed=cfg["experiment"]["random_seed"], target_name=recipe["target_name"])
    x, y, mask = cv.split_tensors(rows, "test", target_name=target["target_name"])
    observed = cv.inverse_processed_array(y.numpy(), target["source_spec"]).ravel()
    frame = pd.DataFrame(dict(city_id=rows.scene_ids[mask].astype(int), year=rows.years[mask], observed=observed))
    return frame, x, y, target, manifest


def write_city_splits(task, manifest):
    prefix = f"{task}_cv"
    folds = cv.generate_fold_manifests(split_manifest_path=manifest, output_dir=OUT / "work" / f"{task}_folds",
                                       folds=CONFIG["cv"]["folds"], seed=CONFIG["cv"]["seed"],
                                       output_prefix=prefix)
    rows = []
    for fold in folds:
        saved = manifest.parent / f"{prefix}_seed{CONFIG['cv']['seed']}" / f"fold_{fold.index}.json"
        reference = json.loads(saved.read_text()) if saved.is_file() else {}
        for split in ("train", "val", "test"):
            key = f"{split}_scene_ids"
            cities = getattr(fold, key)
            if reference and set(cities) != set(map(str, reference[key])):
                raise ValueError(f"Fold assignment mismatch in {saved}")
            rows.extend(dict(fold=fold.index, split=split, city_id=int(city)) for city in cities)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / task / "cv_city_splits.csv", index=False)


def export(task):
    records, provenance = [], []
    prefix = f"{task}_cv"
    for route, group in (("full", CONFIG["reference_group"]), ("no_bh_bf", CONFIG["group"])):
        data, x, y, target, manifest = inputs(task, route)
        assignments = json.loads(manifest.read_text())
        if not set(data.city_id).issubset(map(int, assignments["test_scene_ids"])):
            raise ValueError("Found a city outside the held-out set")
        for fold in range(CONFIG["cv"]["folds"]):
            name = f"{CONFIG['cv']['head']}_fold{fold}"
            path = Path("model") / group / prefix / name / "swin_embedding_scalar_head.pt"
            cp = torch.load(path, map_location="cpu", weights_only=True)
            if cp["target"] != target["target_name"] or cp["fold"] != fold:
                raise ValueError(f"Wrong task or fold in {path}")
            spec = cp["model"]
            model = cv.PooledEmbeddingScalarHead(input_dim=spec["input_dim"], hidden_dim=spec["scalar_hidden_dim"],
                                                 dropout=spec["dropout"])
            model.load_state_dict(cp["model_state_dict"])
            _, pred, scores = cv.evaluate_head(model=model, x=x, y=y, batch_size=cp["variant"]["batch_size"],
                                               device=torch.device("cpu"), target_source_spec=target["source_spec"])
            reference = path.parent / "evaluation/test_metrics.json"
            if reference.is_file():
                native = json.loads(reference.read_text())
                if (native["target"], native["fold"], native["best_epoch"], native["metric_scale"]) != (
                        target["target_name"], fold, cp["best_epoch"], "physical"):
                    raise ValueError(f"Inconsistent evaluation record {reference}")
                for metric in ("count", "r2", "rmse", "mae"):
                    np.testing.assert_allclose(scores[metric], native["metrics"]["global"][metric],
                                               rtol=2e-5, atol=2e-6, err_msg=str(path))
            prediction = cv.inverse_processed_array(pred, target["source_spec"]).ravel()
            records.append(data.assign(fold=fold, route=route, predicted=prediction))
            provenance.append(dict(route=route, fold=fold, best_epoch=cp["best_epoch"], checkpoint=str(path),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rows = pd.concat(records, ignore_index=True)
    paired = rows.pivot(index=["fold", "city_id", "year", "observed"], columns="route", values="predicted")
    if paired.isna().any().any():
        raise ValueError(f"Unpaired predictions for {task}")
    dest = OUT / task
    dest.mkdir(parents=True, exist_ok=True)
    write_city_splits(task, manifest)
    paired.rename(columns={"full": "full_predicted", "no_bh_bf": "no_bh_bf_predicted"}).to_csv(
        dest / "cv_test_predictions.csv", float_format="%.10g")
    pd.DataFrame(provenance).to_csv(dest / "heads.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("traffic", "pm25"), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    export(args.task)
