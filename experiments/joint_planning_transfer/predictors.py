"""The two frozen feature extractors used with the independent traffic Ridge heads."""
from pathlib import Path
import torch
from torch import nn
from torchvision.models import resnet18

from urban_embedding.cli import export_eump_embeddings as exporter
from urban_embedding.models.eump.swin_unet.reconstruction import EumpSwinUnetReconstructionModel
from analyze import CONFIG

ROOT = Path(__file__).resolve().parents[2]


class AdaptedSeCo(nn.Module):
    def __init__(self, width, public_weights=None):
        super().__init__()
        model = resnet18(weights=None)
        model.fc = nn.Identity()
        if public_weights is not None:
            model.load_state_dict(torch.load(public_weights, map_location='cpu', weights_only=True))
        self.backbone = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                model.layer1, model.layer2, model.layer3, model.layer4).requires_grad_(False).eval()
        channels = CONFIG['channels']
        self.mix = nn.Conv2d(len(channels), 3, 1)
        self.spatial = nn.Sequential(nn.Conv2d(len(channels), width, 1), nn.GELU(), nn.Conv2d(width, 3, 3, padding=1))
        with torch.no_grad():
            self.mix.weight.zero_()
            self.mix.bias.zero_()
            for i, ch in enumerate(('POP', 'NDVI', 'NL')):
                self.mix.weight[i, channels.index(ch), 0, 0] = 1
            self.spatial[-1].weight.zero_()
            self.spatial[-1].bias.zero_()
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def spatial_features(self, x, mask=None):
        if mask is not None:
            x = x.masked_fill(mask, 0)
        rgb = ((self.mix(x) + self.spatial(x)).sigmoid() - self.rgb_mean) / self.rgb_std
        if mask is not None:
            rgb = rgb.masked_fill(mask, 0)
        return self.backbone(rgb)

    def forward(self, x):
        return self.spatial_features(x).mean(dim=(-2, -1))


def swin_unet_encoder(spec, cfg, schema, device):
    channels = schema.raster_input_channel_names
    net = EumpSwinUnetReconstructionModel(model_path=str(ROOT / 'model' / cfg['experiment']['pretrain_model']),
            input_channels=len(channels), batch_schema=schema, load_pretrained=False,
            decoder_stages=cfg['model']['decoder_stages'], decoder_min_channels=cfg['model']['decoder_min_channels'])
    ckpt = torch.load(ROOT / spec['encoder'], map_location='cpu', mmap=True, weights_only=True)
    net.load_state_dict(exporter.state_dict_from_checkpoint_payload(ckpt, 'auto'), strict=True)
    encoder = net.backbone.eval().to(device)
    return encoder
