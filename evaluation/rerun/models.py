"""
models.py
---------
Backbones for the revision rerun, behind one interface:

    model = build_model(name, track, num_classes)
    logits = model(batch)               # batch: dict of tensors from data.TileDataset
    model.backbone.family               # 'vit' | 'swin' | 'cnn' | 'other' (picks the FT recipe)

Foundation-model loading follows the working v1 notebooks
(evaluation/<model>/ft_1.0x.ipynb); what changed is the input, which now comes
from inputs.py at each model's own interface.

RGB track ("keep the pretrained RGB filters, drop the rest"): the RGB channels
are placed at their native positions and every other channel is zero. The
first layer is linear, so zero inputs remove exactly those filters' contribution
-- the same as slicing the weights, but it works unchanged for every
architecture. OlmoEarth instead marks the missing band sets as MISSING, its own
mechanism (its 10 m set B02,B03,B04,B08 stays, with B08 zero).

Baselines (Isaac's): ViT-L/16 and ResNet-50, each ImageNet-pretrained (RGB
input, ImageNet statistics) and randomly initialised (native track: 12 S2 bands
+ VV, VH; RGB track: 3 channels).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import inputs as I

# native channel count, and where the RGB track's 3 channels go
LAYOUT = {
    "satlas_s2": (9, [0, 1, 2]),          # TCI R, G, B first
    "prithvi": (6, [0, 1, 2]),            # B02, B03, B04 first (blue, green, red)
    "croma": (12, [1, 2, 3]),             # L2A order B01, B02, B03, B04, ...
}


def place_rgb(x: torch.Tensor, name: str) -> torch.Tensor:
    """(B, 3, H, W) -> (B, C_native, H, W) with zeros outside RGB."""
    c, idx = LAYOUT[name]
    out = x.new_zeros((x.shape[0], c) + tuple(x.shape[2:]))
    out[:, idx] = x
    return out


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.feature_dim, num_classes))

    def forward(self, batch: dict) -> torch.Tensor:
        return self.head(self.backbone(batch))


# ---------------------------------------------------------------------------
# foundation models
# ---------------------------------------------------------------------------

class SatlasS2(nn.Module):
    family, feature_dim = "swin", 1024

    def __init__(self, track: str):
        super().__init__()
        import satlaspretrain_models as spm
        self.track = track
        # 9-channel multi-band Swin-B; native input matches it, so no first-conv surgery
        self.net = spm.Weights().get_pretrained_model(model_identifier="Sentinel2_SwinB_SI_MS", fpn=False)

    def forward(self, batch):
        x = batch["x"] if self.track == "native" else place_rgb(batch["x"], "satlas_s2")
        return self.net(x)[-1].mean(dim=[2, 3])


class SatlasS1(nn.Module):
    family, feature_dim = "swin", 1024

    def __init__(self, track: str):
        super().__init__()
        if track != "native":
            raise ValueError("Satlas S1 is radar only; not in the RGB track")
        import satlaspretrain_models as spm
        self.net = spm.Weights().get_pretrained_model(model_identifier="Sentinel1_SwinB_SI", fpn=False)

    def forward(self, batch):
        return self.net(batch["x"])[-1].mean(dim=[2, 3])


class Prithvi(nn.Module):
    family = "vit"

    def __init__(self, track: str):
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY
        self.track = track
        self.net = BACKBONE_REGISTRY.build("prithvi_eo_v2_300_tl", pretrained=True)
        self.feature_dim = 1024

    def forward(self, batch):
        x = batch["x"] if self.track == "native" else place_rgb(batch["x"], "prithvi")
        out = self.net(x.unsqueeze(2))                      # (B, C, T=1, H, W)
        out = out[-1] if isinstance(out, (list, tuple)) else out
        return out.mean(dim=1) if out.dim() == 3 else out.flatten(2).mean(-1)


class Croma(nn.Module):
    family = "vit"

    def __init__(self, track: str, weights_path: str):
        super().__init__()
        from use_croma import PretrainedCROMA                # from antofuller/CROMA
        self.track = track
        modality = "both" if track == "native" else "optical"
        self.net = PretrainedCROMA(pretrained_path=weights_path, size="base", modality=modality,
                                   image_resolution=I.INPUT_SIZE["croma"])
        self.feature_dim = 768

    def forward(self, batch):
        if self.track == "native":
            return self.net(SAR_images=batch["sar"], optical_images=batch["optical"])["joint_GAP"]
        return self.net(optical_images=place_rgb(batch["optical"], "croma"))["optical_GAP"]


class OlmoEarth(nn.Module):
    family, feature_dim = "vit", 768

    def __init__(self, track: str):
        super().__init__()
        from olmoearth_pretrain_minimal import ModelID, Normalizer, load_model_from_id
        from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.constants import Modality
        from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.datatypes import MaskedOlmoEarthSample, MaskValue
        self.track = track
        # keep only the encoder: the checkpoint also carries the pretraining decoder
        # (29.5M) and a frozen EMA target encoder (114M) that classification never uses
        self.encoder = load_model_from_id(ModelID.OLMOEARTH_V1_1_BASE, load_weights=True).encoder
        self.normalizer, self.modality = Normalizer(std_multiplier=2.0), Modality.SENTINEL2_L2A
        self.sample_cls, self.missing = MaskedOlmoEarthSample, MaskValue.MISSING.value
        # band sets in OlmoEarth order: [B02,B03,B04,B08], [B05,B06,B07,B8A,B11,B12], [B01,B09]
        self.band_set_of = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]

    def forward(self, batch):
        x = batch["s2"]                                       # (B, 12, H, W), reflectance x 10000
        b, _, h, w = x.shape
        arr = x.permute(0, 2, 3, 1).unsqueeze(3)              # (B, H, W, T=1, 12)
        arr = torch.from_numpy(self.normalizer.normalize(self.modality, arr.detach().cpu().numpy()))
        arr = arr.to(x.device, torch.float32)
        mask = torch.zeros(b, h, w, 1, 3, dtype=torch.long, device=x.device)
        if self.track == "rgb":                               # only the 10 m set carries data
            mask[..., 1:] = self.missing
        sample = self.sample_cls(timestamps=batch["timestamp"].unsqueeze(1).long(),
                                 sentinel2_l2a=arr, sentinel2_l2a_mask=mask)
        return self.encoder(sample, patch_size=8)["project_aggregated"]


class DINOv3(nn.Module):
    family, feature_dim = "vit", 1024

    def __init__(self, track: str):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")

    def forward(self, batch):
        out = self.net(pixel_values=batch["x"])               # already TCI + ImageNet stats
        return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state.mean(1)


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------

def _scratch_channels(track: str) -> int:
    return 3 if track == "rgb" else len(I.L2A_BANDS) + 2


class ViTL(nn.Module):
    family, feature_dim = "vit", 1024

    def __init__(self, track: str, pretrained: bool):
        super().__init__()
        import timm
        chans = 3 if pretrained else _scratch_channels(track)
        self.net = timm.create_model("vit_large_patch16_224.augreg_in21k_ft_in1k", pretrained=pretrained,
                                     num_classes=0, in_chans=chans)

    def forward(self, batch):
        return self.net(batch["x"])


class ResNet50(nn.Module):
    family, feature_dim = "cnn", 2048

    def __init__(self, track: str, pretrained: bool):
        super().__init__()
        import torchvision
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = torchvision.models.resnet50(weights=weights)
        chans = 3 if pretrained else _scratch_channels(track)
        if chans != 3:
            net.conv1 = nn.Conv2d(chans, 64, kernel_size=7, stride=2, padding=3, bias=False)
        net.fc = nn.Identity()
        self.net = net

    def forward(self, batch):
        return self.net(batch["x"])


# name -> (constructor, encoder name in inputs.ENCODERS, randomly initialised?)
REGISTRY = {
    "satlas_s2": (lambda t, **k: SatlasS2(t), "satlas_s2", False),
    "satlas_s1": (lambda t, **k: SatlasS1(t), "satlas_s1", False),
    "prithvi": (lambda t, **k: Prithvi(t), "prithvi", False),
    "croma": (lambda t, **k: Croma(t, k["croma_weights"]), "croma", False),
    "olmoearth": (lambda t, **k: OlmoEarth(t), "olmoearth", False),
    "dinov3": (lambda t, **k: DINOv3(t), "dinov3", False),
    "vitl_imagenet": (lambda t, **k: ViTL(t, pretrained=True), "imagenet", False),
    "vitl_scratch": (lambda t, **k: ViTL(t, pretrained=False), "scratch", True),
    "rn50_imagenet": (lambda t, **k: ResNet50(t, pretrained=True), "imagenet", False),
    "rn50_scratch": (lambda t, **k: ResNet50(t, pretrained=False), "scratch", True),
}


def build_model(name: str, track: str, num_classes: int, **kwargs) -> Classifier:
    ctor, _, _ = REGISTRY[name]
    return Classifier(ctor(track, **kwargs), num_classes)
