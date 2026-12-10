"""
Hybrid ConvNeXtV2-Tiny + ViT-Base cross-attention model (rebuilt from best.pt).

best.pt stores ONLY the weights (+ config), not the Python class, so this file
rebuilds the class. Layer names/shapes are matched to the checkpoint exactly
(load_state_dict(strict=True) proves that). The exact forward() wiring cannot be
read from a weights file, so `configure()` offers a few likely wirings and
`check_model.py` picks the one that scores best on real MRI images.

If check_model.py cannot reach ~95%+ accuracy, replace HybridCrossAttention with
the exact class from your training notebook.
"""
import gc
import json
import os
import tempfile
import urllib.request

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(HERE, "best.pt")
VARIANT_PATH = os.path.join(HERE, "model_variant.json")

VARIANTS = [
    "cnn_global_q", "vit_global_q",
    "cnn_tokens_q", "vit_tokens_q",
    "bidir_global", "bidir_tokens",
]


def make_act(name):
    return nn.GELU() if name == "gelu" else nn.ReLU()


class HybridCrossAttention(nn.Module):
    def __init__(self, cnn_arch, vit_arch, num_classes=4, dim=256, feat_dim=768, hidden=512):
        super().__init__()
        self.cnn = timm.create_model(cnn_arch, pretrained=False, num_classes=0)
        self.vit = timm.create_model(vit_arch, pretrained=False, num_classes=0)

        # index 2 is a placeholder (Identity/activation) -> has no weights
        self.cnn_proj = nn.Sequential(nn.Linear(feat_dim, dim), nn.LayerNorm(dim), nn.Identity())
        self.vit_proj = nn.Sequential(nn.Linear(feat_dim, dim), nn.LayerNorm(dim), nn.Identity())
        self.cnn_token_proj = nn.Linear(feat_dim, dim)
        self.vit_token_proj = nn.Linear(feat_dim, dim)

        self.cross_attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, dim)
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.Linear(2 * dim, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

        # Normalisation lives inside the model -> input is a raw [0,1] RGB image
        for n in ("cnn_mean", "cnn_std", "vit_mean", "vit_std"):
            self.register_buffer(n, torch.zeros(1, 3, 1, 1))

        self.variant = "cnn_global_q"

    def configure(self, variant="cnn_global_q", heads=8, act="gelu", proj_act=True):
        assert variant in VARIANTS, variant
        self.variant = variant
        self.cross_attn.num_heads = heads
        self.cross_attn.head_dim = self.cross_attn.embed_dim // heads
        self.cross_ffn[1] = make_act(act)
        self.classifier[1] = make_act(act)
        self.cnn_proj[2] = make_act(act) if proj_act else nn.Identity()
        self.vit_proj[2] = make_act(act) if proj_act else nn.Identity()
        return self

    def extract(self, x):
        """Backbone features (the expensive part)."""
        c = (x - self.cnn_mean) / self.cnn_std
        v = (x - self.vit_mean) / self.vit_std
        cmap = self.cnn.forward_features(c)            # B,768,7,7
        cg = self.cnn.forward_head(cmap)               # B,768
        vtok = self.vit.forward_features(v)            # B,197,768
        vg = vtok[:, 0]                                # B,768 (CLS)
        ctok = cmap.flatten(2).transpose(1, 2)         # B,49,768
        return cg, vg, ctok, vtok

    def _attend(self, q, kv):
        a, _ = self.cross_attn(q, kv, kv, need_weights=False)
        x = self.cross_norm(q + a)
        return self.ffn_norm(x + self.cross_ffn(x))

    def head(self, feats):
        """Fusion + classifier (the cheap part)."""
        cg, vg, ctok, vtok = feats
        cg, vg = self.cnn_proj(cg), self.vit_proj(vg)
        ct, vt = self.cnn_token_proj(ctok), self.vit_token_proj(vtok)
        v = self.variant
        if v == "cnn_global_q":
            fused, other = self._attend(cg[:, None], vt).mean(1), vg
        elif v == "vit_global_q":
            fused, other = self._attend(vg[:, None], ct).mean(1), cg
        elif v == "cnn_tokens_q":
            fused, other = self._attend(ct, vt).mean(1), vg
        elif v == "vit_tokens_q":
            fused, other = self._attend(vt, ct).mean(1), cg
        elif v == "bidir_global":
            fused = self._attend(cg[:, None], vt).mean(1)
            other = self._attend(vg[:, None], ct).mean(1)
        else:  # bidir_tokens
            fused = self._attend(ct, vt).mean(1)
            other = self._attend(vt, ct).mean(1)
        return self.classifier(torch.cat([fused, other], dim=1))

    def forward(self, x):
        return self.head(self.extract(x))


def preprocess(img: Image.Image, size=224):
    """PIL image -> (1,3,size,size) float tensor in [0,1]."""
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def ensure_weights(path=CKPT_PATH):
    """Return the path of best.pt; download it from the MODEL_URL environment variable if missing."""
    if os.path.exists(path):
        return path
    url = os.environ.get("MODEL_URL")
    if not url:
        raise FileNotFoundError(
            "best.pt not found. Put it next to the app, or set MODEL_URL to a download link."
        )
    try:  # is the app folder writable? (it is not on some hosts)
        open(path + ".part", "wb").close()
    except OSError:
        path = os.path.join(tempfile.gettempdir(), "best.pt")
        if os.path.exists(path):
            return path
    print(f"Downloading model weights from {url} ...", flush=True)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)
    print("Download finished.", flush=True)
    return path


def build_model(ckpt_path=CKPT_PATH, load_variant=True):
    ckpt_path = ensure_weights(ckpt_path)
    try:  # mmap keeps RAM low (important on free hosts)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = HybridCrossAttention(cfg["cnn_arch"], cfg["vit_arch"], num_classes=len(cfg["classes"]))
    model.load_state_dict(ckpt["model"], strict=True)   # fails loudly on any mismatch
    del ckpt
    gc.collect()
    settings = {"variant": "cnn_global_q", "heads": 8, "act": "gelu", "proj_act": True}
    if load_variant and os.path.exists(VARIANT_PATH):
        with open(VARIANT_PATH) as f:
            settings.update(json.load(f))
    elif load_variant:
        print("WARNING: model_variant.json not found - run check_model.py first!")
    model.configure(**settings)
    model.eval()
    return model, cfg["classes"], cfg.get("input_size", 224)
