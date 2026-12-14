"""Shared pieces of the HCM-VPR benchmark: data access, model loading and descriptor extraction.

Three methods are compared on the same split, preprocessing and scorer:

* MegaLoc      - gmberton/MegaLoc, pinned commit + Hugging Face revision (same as demo_retrieval.py).
* CliqueMining - SALAD architecture (serizba/salad) with the official cliquemining.ckpt weights,
                 loaded exactly as gmberton/VPR-methods-evaluation does.
* AnyLoc       - AnyLoc-VLAD-DINOv2 (ViT-G/14, layer 31, value facet, 32 clusters) from AnyLoc/DINO.

Images that are not unpacked under data/mapillary_hcm_vpr_v2/images are read straight from the
Kaggle zip, so the 108k training images never have to be extracted.
"""

from __future__ import annotations

import io
import os
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "mapillary_hcm_vpr_v2"
DATA_ZIP = ROOT / "data" / "_kaggle_download" / "hcm-vpr-dts.zip"
ZIP_PREFIX = "mapillary_hcm_vpr_v2/"
BENCH = ROOT / "outputs" / "hcm_benchmark"
CACHE = ROOT / ".demo-cache"
CLIQUEMINING_ZIP = ROOT / "outputs" / "cliqueminine_checkpoint.zip"
CLIQUEMINING_CKPT = CACHE / "cliquemining.ckpt"

# Pinned upstream code. dinov2 itself is pulled by these repos from facebookresearch/dinov2.
SALAD_HUB = "serizba/salad:6aede13a3f6c25750bf7fde10209c06cb73060bb"
ANYLOC_HUB = "AnyLoc/DINO:eea7d4ca95c132c4ef5e84cd618679d484821945"

IMAGE_SIZE = 322  # MegaLoc paper protocol, also used for every baseline in docs/ket_qua_thuc_nghiem.md
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SPLITS = ("val_queries", "val_database", "test_queries", "test_database")
ImageFile.LOAD_TRUNCATED_IMAGES = True


# --------------------------------------------------------------------------- data

def read_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / f"{name}.csv", dtype={"image_id": str, "sequence_id": str})
    df["route_block"] = df["split_block"].astype(str)
    df["heading_deg"] = df["heading"]
    return df


def manifest_path(name: str) -> Path:
    """CSV in the format scripts/evaluate_vpr.py expects (route_block = 1.5 km split block)."""
    path = BENCH / "manifests" / f"{name}.csv"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["image_id", "sequence_id", "utm_e", "utm_n", "heading_deg", "route_block", "image_path"]
        read_split(name)[cols].to_csv(path, index=False)
    return path


def zip_index(rel_paths) -> dict:
    """rel_path -> (local header offset, compressed size, method) for images not unpacked under DATA.

    Built once from the zip's central directory (cached in outputs/hcm_benchmark/zip_index.npz).
    Workers get this small dict instead of each parsing 120k ZipInfo objects, which exhausted the
    Windows commit limit during training.
    """
    cache = BENCH / "zip_index.npz"
    if cache.is_file() and cache.stat().st_mtime >= DATA_ZIP.stat().st_mtime:
        with np.load(cache) as z:
            names, offsets, sizes, methods = z["names"], z["offsets"], z["sizes"], z["methods"]
    else:
        with zipfile.ZipFile(DATA_ZIP) as zf:
            infos = [i for i in zf.infolist() if i.filename.startswith(ZIP_PREFIX + "images/")]
        names = np.array([i.filename[len(ZIP_PREFIX):] for i in infos])
        offsets = np.array([i.header_offset for i in infos], dtype=np.int64)
        sizes = np.array([i.compress_size for i in infos], dtype=np.int64)
        methods = np.array([i.compress_type for i in infos], dtype=np.int16)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, names=names, offsets=offsets, sizes=sizes, methods=methods)
    lookup = {n: k for k, n in enumerate(names.tolist())}
    index = {}
    for p in set(rel_paths):
        if not (DATA / p).is_file():
            k = lookup[p]
            index[p] = (int(offsets[k]), int(sizes[k]), int(methods[k]))
    return index


class ImageStore:
    """Open an image from data/mapillary_hcm_vpr_v2 or, if not unpacked, from the Kaggle zip."""

    def __init__(self, rel_paths=()):
        self.index = zip_index(rel_paths) if DATA_ZIP.is_file() else {}
        self._file = None
        self._pid = None

    def __getstate__(self):  # DataLoader workers reopen the zip file themselves
        return {"index": self.index, "_file": None, "_pid": None}

    def _read_member(self, offset, size, method) -> bytes:
        if self._file is None or self._pid != os.getpid():
            self._file, self._pid = DATA_ZIP.open("rb"), os.getpid()
        f = self._file
        f.seek(offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"bad zip local header at {offset}")
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        f.seek(offset + 30 + name_len + extra_len)
        data = f.read(size)
        if method == zipfile.ZIP_DEFLATED:
            return zlib.decompress(data, -15)
        if method == zipfile.ZIP_STORED:
            return data
        raise ValueError(f"unsupported zip compression {method}")

    def open(self, rel_path: str) -> Image.Image:
        entry = self.index.get(rel_path)
        source = (DATA / rel_path).open("rb") if entry is None else io.BytesIO(self._read_member(*entry))
        with source, Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB")


def eval_transform(size: int = IMAGE_SIZE):
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class ImageListDataset(Dataset):
    def __init__(self, rel_paths, transform):
        self.paths = list(rel_paths)
        self.transform = transform
        self.store = ImageStore(self.paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(self.store.open(self.paths[i])), i


# --------------------------------------------------------------------------- models

def _megaloc(weights: Path | None):
    import demo_retrieval  # pinned MegaLoc source (SHA-256 checked) and HF revision

    model_type = demo_retrieval.model_class()
    if weights is None:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = hf_hub_download("gberton/MegaLoc", "model.safetensors",
                               revision=demo_retrieval.WEIGHTS_REVISION, cache_dir=CACHE / "huggingface")
        state = load_file(path)
    else:
        state = torch.load(weights, map_location="cpu", weights_only=False)["model_state_dict"]
    model = model_type()
    model.load_state_dict(state)
    return model


def cliquemining_ckpt() -> Path:
    if not CLIQUEMINING_CKPT.is_file():
        with zipfile.ZipFile(CLIQUEMINING_ZIP) as zf:
            CLIQUEMINING_CKPT.parent.mkdir(parents=True, exist_ok=True)
            with zf.open("cliquemining-ckpt/cliquemining.ckpt") as src, CLIQUEMINING_CKPT.open("wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    return CLIQUEMINING_CKPT


def _cliquemining(weights: Path | None):
    # Same as VPR-methods-evaluation/vpr_models/clique_mining.py: SALAD architecture + CliqueMining weights.
    model = torch.hub.load(SALAD_HUB, "dinov2_salad", trust_repo=True)
    saved = torch.load(weights or cliquemining_ckpt(), map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"] if "model_state_dict" in saved else saved["state_dict"])
    return model


class AnyLocEncoder(nn.Module):
    """AnyLoc-VLAD-DINOv2 from the official AnyLoc/DINO hub code.

    ViT-G runs in fp16 (as in the team's earlier AnyLoc reproduction); VLAD is computed in fp32.
    Blocks after layer 31 are dropped: the value facet is read from block 31, so the descriptor is
    unchanged and extraction is ~20% faster.
    """

    def __init__(self, anyloc_model):
        super().__init__()
        extractor = anyloc_model.dino_extractor
        dino = extractor.dino_model
        dino.blocks = dino.blocks[: extractor.layer + 1]
        dino.half()
        self.extractor = extractor
        self.vlad = anyloc_model.vlad if hasattr(anyloc_model, "vlad") else None

    def patch_features(self, x):
        return self.extractor(x.half()).float()  # [B, N, 1536], L2-normalised per patch

    def forward(self, x):
        feats = self.patch_features(x)
        with torch.autocast("cuda", enabled=False):  # VLAD assignment/residuals in fp32
            return self.vlad.generate(feats)


def _anyloc(domain: str | None, vocab: Path | None, device):
    if vocab is not None:
        base = torch.hub.load(ANYLOC_HUB, "get_vlad_model", domain=None, device=device, trust_repo=True)
        base.vlad.c_centers = torch.load(vocab, map_location=device).float()
        base.vlad.fit(None)
        base.clusters_fitted = True
    else:
        base = torch.hub.load(ANYLOC_HUB, "get_vlad_model", domain=domain or "urban", device=device,
                              trust_repo=True)
    return AnyLocEncoder(base)


def load_model(method: str, weights: Path | None = None, *, domain: str | None = None,
               vocab: Path | None = None, device="cuda") -> nn.Module:
    if method == "megaloc":
        model = _megaloc(weights)
    elif method == "cliquemining":
        model = _cliquemining(weights)
    elif method == "anyloc":
        return _anyloc(domain, vocab, device).eval()
    else:
        raise ValueError(f"unknown method {method}")
    return model.to(device).eval()


# --------------------------------------------------------------------------- extraction

@torch.no_grad()
def encode(model: nn.Module, rel_paths, *, batch_size=32, num_workers=4, size=IMAGE_SIZE,
           amp=True, out_dtype=np.float32, desc="encode") -> np.ndarray:
    from tqdm.auto import tqdm

    loader = DataLoader(ImageListDataset(rel_paths, eval_transform(size)), batch_size=batch_size,
                        num_workers=num_workers, pin_memory=True,
                        persistent_workers=False)
    out = None
    device = next((p.device for p in model.parameters()), torch.device("cuda"))
    for images, idx in tqdm(loader, desc=desc, leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            d = model(images.to(device, non_blocking=True))
        d = F.normalize(d.float(), dim=1).cpu().numpy().astype(out_dtype)
        if out is None:
            out = np.empty((len(loader.dataset), d.shape[1]), dtype=out_dtype)
        out[idx.numpy()] = d
    if not np.isfinite(out.astype(np.float32, copy=False)).all():
        raise FloatingPointError("non-finite descriptors")
    return out


def save_npz(path: Path, image_ids, descriptors):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, image_ids=np.asarray(image_ids, dtype=str), descriptors=descriptors)
    tmp.replace(path)


# --------------------------------------------------------------------------- scoring (validation)

def gps_recall(q_desc, db_desc, q_df, db_df, ks=(1, 5, 10), radius=25.0):
    """Recall@k by GPS radius, same-sequence references excluded (mirrors scripts/evaluate_vpr.py)."""
    q = torch.as_tensor(q_desc, dtype=torch.float32)
    d = torch.as_tensor(db_desc, dtype=torch.float32)
    scores = (q @ d.T).numpy()
    same_seq = q_df.sequence_id.to_numpy()[:, None] == db_df.sequence_id.to_numpy()[None, :]
    scores[same_seq] = -np.inf
    top = np.argsort(-scores, axis=1, kind="stable")[:, : max(ks)]
    qxy = q_df[["utm_e", "utm_n"]].to_numpy()
    dxy = db_df[["utm_e", "utm_n"]].to_numpy()
    dist = np.linalg.norm(dxy[top] - qxy[:, None, :], axis=2)
    return {f"R@{k}": float(100 * (dist[:, :k] <= radius).any(axis=1).mean()) for k in ks}
