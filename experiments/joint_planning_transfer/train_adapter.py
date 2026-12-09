"""Fit the SeCo-ResNet18 spatial input adapter on the MAE-v3 reconstruction/auxiliary targets."""
import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from urban_embedding.data.processed.dataset import build_eump_dataloaders, collate_processed_samples
from urban_embedding.data.processed.pipeline_spec import PipelineSpec
from urban_embedding.training.eump.swin_reconstruction.trainer import EumpSwinReconstructionTrainer
from urban_embedding.training.schedulers import build_warmup_cosine_scheduler
from analyze import CONFIG
from predictors import AdaptedSeCo

TRAIN = CONFIG['training']['adapter']
SEED = CONFIG['training']['seed']
SECO = CONFIG['tci']['SeCo + Ridge']


def fixed_batches():
    with initialize_config_dir(config_dir=str(ROOT / 'configs'), version_base=None):
        cfg = OmegaConf.to_container(compose(config_name='train', overrides=[
            'pipeline=' + TRAIN['pipeline'], CONFIG['data']]), resolve=True)
    pipeline = dict(cfg['pipeline'], crop_size=TRAIN['crop'], num_workers=0, persistent_workers=False)
    spec = PipelineSpec.from_mapping(pipeline)
    train, val, _, schema = build_eump_dataloaders(data_config=cfg['data'], pipeline_spec=spec,
            logger=logging.getLogger(__name__), random_seed=SEED, batch_size=1, local_rank=0,
            world_size=1, is_distributed=False, shuffle_train=False)
    if list(schema.raster_input_channel_names) != CONFIG['channels']:
        raise ValueError('Unexpected adapter input schema')
    # Select years from each half of the available acquisition period for each training city.
    batches, samples = {}, []
    rng = np.random.default_rng(SEED)
    for name, ds in [('train', train.dataset), ('val', val.dataset)]:
        selected = []
        for _, group in pd.DataFrame(ds.rows).groupby('scene_id', sort=True):
            years = group.sort_values('year').index.to_numpy()
            for stratum in np.array_split(years, min(len(years), TRAIN[name + '_years_per_city'])):
                selected.append(int(rng.choice(stratum)))
        rng.shuffle(selected)
        samples.extend(dict(split=name, city_id=ds.rows[i]['scene_id'], year=ds.rows[i]['year']) for i in selected)
        dl = DataLoader(Subset(ds, selected), batch_size=TRAIN['batch_size'], num_workers=0,
                        collate_fn=collate_processed_samples)
        batches[name] = list(dl)
    return batches, pd.DataFrame(samples), schema, spec.loss_config, cfg['reconstruct']['mask_ratio']


class Pretrainer(nn.Module):
    def __init__(self, schema, weights):
        super().__init__()
        self.config = SimpleNamespace(patch_size=TRAIN['patch'])
        self.encoder = AdaptedSeCo(SECO['adapter_width'], weights)
        self.raster = nn.Sequential(nn.Conv2d(512, 64, 1), nn.GELU(),
                                    nn.Conv2d(64, schema.raster_output_channels * 16, 1), nn.PixelShuffle(4))
        self.scalar = nn.ModuleDict({t.name: nn.Linear(512, t.channels) for t in schema.scalar_targets})

    def forward(self, x, mask):
        spatial = self.encoder.spatial_features(x, mask)
        pooled = spatial.mean(dim=(-2, -1))
        raster = F.interpolate(self.raster(spatial), size=x.shape[-2:], mode='bilinear', align_corners=False)
        return raster, {name: head(pooled) for name, head in self.scalar.items()}


class Objective(EumpSwinReconstructionTrainer):
    """Reuse the production patch masks, target weights and loss reduction."""
    def __init__(self, model, schema, loss_cfg, ratio):
        self.device = torch.device('cuda')
        self.model, self.batch_schema = model, schema
        self.loss_config, self.mask_ratio = loss_cfg, ratio

    def loss(self, batch):
        mask = self._build_bool_mask(batch)
        b, _, h, w = batch.raster_inputs.shape
        mask_px = self._masked_patch_tensor(mask, batch_size=b, height=h, width=w)
        raster, scalar = self.model(batch.raster_inputs, mask_px)
        return self._compute_loss(batch, raster, scalar, mask).total


def train(weights, output):
    with weights.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SECO['source_sha256']:
            raise ValueError('Unexpected SeCo initialization')
    torch.set_num_threads(1)
    batches, samples, schema, loss_cfg, ratio = fixed_batches()
    if samples.groupby('split').size().to_dict() != {'train': 1506, 'val': 161}:
        raise ValueError('Unexpected MAE-v3 city-year sample')
    output.mkdir(parents=True, exist_ok=True)
    samples.to_csv(output / 'adapter_samples.csv', index=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = Pretrainer(schema, weights).cuda().eval()
    objective = Objective(model, schema, loss_cfg, ratio)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=TRAIN['lr'], weight_decay=TRAIN['weight_decay'])
    scheduler, _ = build_warmup_cosine_scheduler(optimizer=optimizer, base_lr=TRAIN['lr'],
            num_batches=len(batches['train']), accumulation_steps=1, epochs=TRAIN['epochs'], warmup_fraction=.2,
            lr_start_factor=.1, lr_end_factor=.1)
    best = float('inf')
    history = []
    rng = np.random.default_rng(SEED)
    for epoch in range(TRAIN['epochs'] + 1):
        train_losses = []
        if epoch:
            for i in rng.permutation(len(batches['train'])):
                optimizer.zero_grad(set_to_none=True)
                loss = objective.loss(batches['train'][i].to('cuda'))
                loss.backward()
                optimizer.step()
                scheduler.step()
                train_losses.append(loss.detach().item())
        with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(SEED)
            losses = [objective.loss(b.to('cuda')).item() for b in batches['val']]
        val_loss = np.average(losses, weights=[len(b.raster_inputs) for b in batches['val']])
        if not np.isfinite(val_loss) or not np.isfinite(train_losses).all():
            raise ValueError(f'Nonfinite loss at epoch {epoch}')
        history.append(dict(epoch=epoch, train_loss=np.mean(train_losses) if train_losses else None, validation_loss=val_loss))
        if val_loss < best:
            best = val_loss
            torch.save(model.encoder.state_dict(), output / 'encoder.pt')
        pd.DataFrame(history).to_csv(output / 'adapter_loss.csv', index=False)
        print(f'epoch {epoch} validation {val_loss:.8f} best {best:.8f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-weights', type=Path,
            default=ROOT / 'model/joint_planning_transfer/seco' / Path(SECO['source_revision']).name)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'outputs/refit/seco')
    args = parser.parse_args()
    train(args.public_weights, args.output_dir)
