"""Train and evaluate the EUMP pooled regression head on the fixed city split."""
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from script.experiments import run_city_scalar_cv as cv


def embedding_rows(task, cfg, output, *, data_profile):
    recipe = cv.load_city_scalar_cv_config(cv.CONFIG_DIR / "run/eump_full" / f"{task}_cv.yaml")
    emb, data = recipe["embedding"], cfg["data"]
    cache = cv.resolve_embedding_output_path(
        cfg=emb, data_config=data, output_prefix=recipe["output_prefix"],
        cache_dir=Path(data["eump_root"]) / "manifest/cache/swin_embeddings",
    )
    cv.ensure_embedding_cache(cfg=emb, data_overrides=[f"data={data_profile}"], output_path=cache,
                              commands_log=output / "embedding_export.log", dry_run=False)
    manifest = Path(data["split_manifest_path"])
    # Only the manifest path is used to assign examples in this shared reader.
    fixed = cv.FoldSpec(index=0, path=manifest, train_scene_ids=(), val_scene_ids=(), test_scene_ids=())
    return cv.load_city_scalar_rows_for_fold(
        data_config=data, pipeline_config=cfg["pipeline"], fold=fixed, embedding_table=cv.load_embedding_table(cache),
        random_seed=cfg["experiment"]["random_seed"], target_name=recipe["target_name"],
    )


def train_head(rows, target, cfg, path):
    down, seed = cfg["downstream"], cfg["experiment"]["random_seed"]
    x, y, _ = cv.split_tensors(rows, "train", target_name=target["target_name"])
    xv, yv, _ = cv.split_tensors(rows, "val", target_name=target["target_name"])
    cv.set_reproducible(seed)
    hidden_dim = cfg["model"]["scalar_hidden_dim"]
    dropout = cfg["model"]["dropout"]
    head = cv.PooledEmbeddingScalarHead(input_dim=x.shape[1], hidden_dim=hidden_dim, dropout=dropout)
    batch = down["batch_size"]
    opt = torch.optim.AdamW(head.parameters(), lr=down["lr"], weight_decay=down["weight_decay"])
    scheduler, _ = cv.build_warmup_cosine_scheduler(
        optimizer=opt, base_lr=down["lr"], num_batches=math.ceil(len(x) / batch), accumulation_steps=1,
        epochs=down["epochs"], **asdict(cv.normalize_warmup_cosine_scheduler_config(down["scheduler"])),
    )
    loader = DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best, history = math.inf, []
    for epoch in range(1, down["epochs"] + 1):
        head.train()
        total = 0.
        for xb, yb in loader:
            opt.zero_grad()
            loss = (head(xb) - yb).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.)
            opt.step()
            scheduler.step()
            total += loss.item() * len(xb)
        val, _, scores = cv.evaluate_head(model=head, x=xv, y=yv, batch_size=batch, device=torch.device("cpu"),
                                          target_source_spec=target["source_spec"])
        history.append(dict(epoch=epoch, train_mae_processed=total / len(x), val_mae_processed=val,
                            val_rmse_physical=scores["rmse"], val_r2=scores["r2"]))
        if val < best:
            best = val
            torch.save(dict(model_state_dict=head.state_dict(), seed=seed, target=target["target_name"],
                            model=dict(input_dim=x.shape[1], scalar_hidden_dim=hidden_dim, dropout=dropout),
                            split_manifest=cfg["data"]["split_manifest_path"], best_epoch=epoch, best_metric=val), path)
    pd.DataFrame(history).to_csv(path.parent / "training_history.csv", index=False)


def predictions(rows, target, cfg, path):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    model = cp["model"]
    head = cv.PooledEmbeddingScalarHead(input_dim=model["input_dim"], hidden_dim=model["scalar_hidden_dim"],
                                        dropout=model["dropout"])
    head.load_state_dict(cp["model_state_dict"])
    x, y, mask = cv.split_tensors(rows, "test", target_name=target["target_name"])
    _, pred, _ = cv.evaluate_head(model=head, x=x, y=y, batch_size=cfg["downstream"]["batch_size"],
                                  device=torch.device("cpu"), target_source_spec=target["source_spec"])
    return pd.DataFrame(dict(scene_id=rows.scene_ids[mask].astype(int), year=rows.years[mask],
                             observed=cv.inverse_processed_array(y.numpy(), target["source_spec"]).ravel(),
                             predicted=cv.inverse_processed_array(pred, target["source_spec"]).ravel()))
