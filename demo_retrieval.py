"""Read the Mapillary pilot and run the MegaLoc checkpoint used by the notebooks."""

import csv
import hashlib
from dataclasses import dataclass
from io import BytesIO
from math import hypot, isfinite
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATASET_V1 = ROOT / "data" / "mapillary_hcm_vpr_v1"
DATASET_V2 = ROOT / "data" / "mapillary_hcm_vpr_v2"
# Ưu tiên bộ v2 (~120k ảnh, split địa lý + temporal) khi đã tải ảnh val/test về; nếu chưa có thì dùng pilot v1.
DATASET = DATASET_V2 if (DATASET_V2 / "test_database.csv").is_file() else DATASET_V1
OUTPUTS = ROOT / "outputs"
CACHE = ROOT / ".demo-cache"
CHECKPOINT_MEMBER = "megaloc_vietnam/megaloc_hcm_best.pt"
CHECKPOINT_V19 = OUTPUTS / "megaloc-fine-tune-v19" / CHECKPOINT_MEMBER  # Kaggle v19: train trên v2, distill + tắt dropout
CHECKPOINT_V2 = OUTPUTS / "megaloc-fine-tune-v2" / CHECKPOINT_MEMBER
CHECKPOINT_V2_ZIP = OUTPUTS / "megaloc-fine-tune-v2.zip"
CHECKPOINT_ZIP = OUTPUTS / "megaloc-fine-tune.zip"
MODEL_COMMIT = "5fe0dd697c4a70ba3e23607f6716ab3c606b16db"
MODEL_SOURCE_SHA256 = "e3a66ae823abbbbc5e7975c649419a33036400eaa9fa5a955dd97eaa37f46c75"
WEIGHTS_REVISION = "a0f34722c4297ff787e022433799250180860af7"
GPS_THRESHOLD_M = 25


@dataclass(frozen=True)
class SceneImage:
    image_id: str
    path: Path
    sequence_id: str
    latitude: float
    longitude: float
    utm_e: float
    utm_n: float
    creator: str

    @property
    def source_url(self):
        return f"https://www.mapillary.com/app/?pKey={self.image_id}"


def read_manifest(split, role):
    manifest = DATASET / f"{split}_{role}.csv"
    images = []
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            path = (DATASET / row["image_path"]).resolve()
            if not path.is_relative_to(DATASET) or not path.is_file():
                raise FileNotFoundError(f"Thiếu ảnh trong {manifest.name}: {row['image_path']}")
            coordinates = tuple(float(row[key]) for key in ("latitude", "longitude", "utm_e", "utm_n"))
            image_id = row["image_id"]
            if not all(map(isfinite, coordinates)) or not (image_id.isascii() and image_id.isdigit()):
                raise ValueError(f"ID hoặc tọa độ không hợp lệ trong {manifest.name}: {image_id}")
            images.append(SceneImage(image_id, path, row["sequence_id"], *coordinates, row["creator"]))
    if not images:
        raise ValueError(f"Danh sách ảnh trống: {manifest.name}")
    return images


def read_image(source):
    if isinstance(source, (bytes, bytearray, memoryview)):
        source = BytesIO(source)
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def distance_m(query, candidate):
    return hypot(query.utm_e - candidate.utm_e, query.utm_n - candidate.utm_n)


def rank_matches(query_descriptor, gallery_descriptors, gallery, top_k, query=None):
    scores = np.clip(gallery_descriptors @ query_descriptor, -1.0, 1.0)
    ranked = []
    for index in np.argsort(-scores, kind="stable"):
        candidate = gallery[index]
        if query and (
            candidate.image_id == query.image_id
            or (query.sequence_id and query.sequence_id == candidate.sequence_id)
        ):
            continue
        ranked.append((candidate, float(scores[index])))
        if len(ranked) == top_k:
            break
    return ranked


def checkpoint_input():
    for path in (CHECKPOINT_V19, CHECKPOINT_V2, CHECKPOINT_V2_ZIP, OUTPUTS / CHECKPOINT_MEMBER, CHECKPOINT_ZIP):
        if path.is_file():
            return path
    return None


def checkpoint_file(path):
    if path.suffix == ".pt":
        return path
    with ZipFile(path) as archive:
        member = archive.getinfo(CHECKPOINT_MEMBER)
        target = CACHE / f"megaloc-hcm-{member.CRC:08x}.pt"
        if target.is_file() and target.stat().st_size == member.file_size:
            return target
        with archive.open(member) as source:
            cache_file(target, source)
    return target


def cache_file(target, source):
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=target.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            copyfileobj(source, handle, length=1024 * 1024)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def model_class():
    source_path = CACHE / f"megaloc-{MODEL_COMMIT}.py"
    if source_path.is_file():
        source = source_path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/gmberton/MegaLoc/{MODEL_COMMIT}/megaloc_model.py"
        with urlopen(url, timeout=30) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != MODEL_SOURCE_SHA256:
        raise ValueError("Mã nguồn MegaLoc không khớp SHA-256. Hãy kiểm tra tệp cache.")
    if not source_path.is_file():
        cache_file(source_path, BytesIO(source))
    namespace = {"__name__": "megaloc_upstream"}
    exec(compile(source, str(source_path), "exec"), namespace)
    return namespace["MegaLoc"]


def load_model(checkpoint):
    import torch
    from torchvision import transforms

    model_type = model_class()
    if checkpoint is None:
        from huggingface_hub import constants, hf_hub_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
        from safetensors.torch import load_file

        try:
            path = hf_hub_download(
                "gberton/MegaLoc", "model.safetensors", revision=WEIGHTS_REVISION, cache_dir=CACHE / "huggingface"
            )
        except (HfHubHTTPError, LocalEntryNotFoundError) as error:
            raise RuntimeError(f"Không tải được trọng số từ {constants.ENDPOINT}. Hãy kiểm tra kết nối mạng.") from error
        weights = load_file(path)
        image_size, epoch = 322, None
    else:
        saved = torch.load(checkpoint_file(checkpoint), map_location="cpu", weights_only=True, mmap=True)
        weights = saved["model_state_dict"]
        image_size, epoch = saved.get("image_size", 322), saved.get("epoch")

    with torch.device("meta"):
        model = model_type()
    model.load_state_dict(weights, assign=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return model, preprocess, device, epoch


def encode_images(runtime, sources):
    import torch

    model, preprocess, device, _ = runtime
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(sources), 4):
            batch = torch.stack([preprocess(read_image(source)) for source in sources[offset:offset + 4]])
            descriptors = model(batch.to(device))
            vectors.append(torch.nn.functional.normalize(descriptors.float(), dim=1).cpu().numpy())
    vectors = np.concatenate(vectors)
    if not np.isfinite(vectors).all():
        raise ValueError("MegaLoc trả về descriptor có giá trị không hữu hạn.")
    return vectors


def gallery_cache_path(checkpoint, checkpoint_version, paths):
    key = hashlib.sha256(repr((str(checkpoint), checkpoint_version, [str(p) for p in paths])).encode()).hexdigest()
    return CACHE / "gallery-index" / f"{key[:24]}.npy"


def encode_gallery(runtime, checkpoint, checkpoint_version, paths):
    """Mã hóa kho ảnh tham chiếu một lần và lưu ra đĩa, để lần khởi động sau không phải mã hóa lại."""
    target = gallery_cache_path(checkpoint, checkpoint_version, paths)
    if target.is_file():
        vectors = np.load(target, allow_pickle=False)
        if vectors.ndim == 2 and len(vectors) == len(paths) and np.isfinite(vectors).all():
            return vectors
    vectors = encode_images(runtime, list(paths))
    buffer = BytesIO()
    np.save(buffer, vectors, allow_pickle=False)
    buffer.seek(0)
    cache_file(target, buffer)
    return vectors
