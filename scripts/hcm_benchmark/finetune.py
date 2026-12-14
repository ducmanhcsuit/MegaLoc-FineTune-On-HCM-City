"""Fine-tune CliqueMining (or MegaLoc, with the identical recipe) on HCM-VPR train_split.csv.

Recipe = the official CliqueMining training (serizba/cliquemining main.py), adapted to HCM:

* Model: DINOv2-B/14 + SALAD-style aggregator, starting from the released weights. Only the last
  4 transformer blocks, the final norm and the aggregator are trained (num_trainable_blocks=4).
* Loss: pytorch-metric-learning MultiSimilarityLoss(alpha=1, beta=50, base=0, dot product) with
  MultiSimilarityMiner(epsilon=0.1, cosine), computed per branch and summed, as in the official code.
* Each batch has two branches of P places x up to K images (HCM places hold 2-4 images):
    - random:  places drawn uniformly (stands in for the GSV-Cities branch);
    - clique:  CliqueMining's hard-batch sampling. A seed place is drawn, every other place gets
               weight max(d) - d where d is the descriptor distance between place representatives
               (recomputed with the current model at 322 px before each epoch), places are drawn with
               those weights and kept only if all their images are >= --geo-sep m from images already
               in the batch (the official code removes graph neighbours within 25 m).
  HCM place_id groups (same ~grid cell and heading bin, >= 2 sequences) play the role of cliques.
* Extra guard (not in the official code): negative pairs closer than --geo-sep metres are dropped
  from the mined pairs, because adjacent HCM places can show the same scene.
* AdamW, weight decay 9.5e-9, linear LR decay to 0.2x, fp16 autocast, RandAugment(3), 224 px train,
  322 px eval. The LR is lowered from 6e-5 (training from DINOv2) because we start from a trained model.
* Model selection: Recall@1 (25 m, same-sequence references excluded) on val_queries/val_database
  after every epoch; epoch 0 is the starting checkpoint, so "best" can be the original weights.

Example: python scripts/hcm_benchmark/finetune.py --model cliquemining --lr 1e-5
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T

from common import (BENCH, DATA, IMAGE_SIZE, MEAN, STD, ImageStore, encode, gps_recall, load_model,
                    read_split)


# --------------------------------------------------------------------------- data

def train_transform(size):
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
        T.RandAugment(num_ops=3, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class TrainImages(Dataset):
    """Index i + branch * N  ->  (image, place code, UTM xy, branch)."""

    def __init__(self, df, size):
        self.paths = df.image_path.tolist()
        self.place = df.place_code.to_numpy()
        self.xy = df[["utm_e", "utm_n"]].to_numpy(np.float32)
        self.transform = train_transform(size)
        self.store = ImageStore(self.paths)

    def __len__(self):
        return 2 * len(self.paths)

    def __getitem__(self, idx):
        branch, i = divmod(idx, len(self.paths))
        image = self.transform(self.store.open(self.paths[i]))
        return image, int(self.place[i]), torch.from_numpy(self.xy[i]), branch


class CliqueBatchSampler(Sampler):
    def __init__(self, df, places_per_branch, imgs_per_place, steps, geo_sep, seed):
        self.n_images = len(df)
        groups = df.groupby("place_code").indices
        self.place_imgs = [np.asarray(groups[c]) for c in range(len(groups))]
        self.xy = df[["utm_e", "utm_n"]].to_numpy(np.float64)
        self.P, self.K, self.steps, self.geo_sep, self.seed = places_per_branch, imgs_per_place, steps, geo_sep, seed
        self.epoch = 0
        self.place_desc = None  # torch fp32 [n_places, D] on CPU (keeps VRAM for training), set each epoch
        self.stats = {"clique_draws": 0, "clique_rejected": 0}

    def __len__(self):
        return self.steps

    def _images(self, rng, place):
        imgs = self.place_imgs[place]
        return rng.choice(imgs, size=min(self.K, len(imgs)), replace=False).tolist()

    def _clique_places(self, rng):
        n = len(self.place_imgs)
        seed_place = int(rng.integers(n))
        with torch.no_grad():
            sim = self.place_desc @ self.place_desc[seed_place]
            d = torch.sqrt(torch.clamp(2 - 2 * sim, min=0))
            w = d.max() - d
            w[seed_place] = 0
            w = w.numpy().astype(np.float64)
        w /= w.sum()
        chosen = [seed_place]
        taken = self.xy[self.place_imgs[seed_place]]
        for _attempt in range(100):
            if len(chosen) == self.P:
                break
            for c in rng.choice(n, size=min(8 * self.P, int(np.count_nonzero(w))), replace=False, p=w):
                if c in chosen:
                    continue
                self.stats["clique_draws"] += 1
                pts = self.xy[self.place_imgs[c]]
                gap = np.sqrt(((pts[:, None, :] - taken[None, :, :]) ** 2).sum(-1)).min()
                if gap < self.geo_sep:
                    self.stats["clique_rejected"] += 1
                    continue
                chosen.append(int(c))
                taken = np.concatenate([taken, pts])
                if len(chosen) == self.P:
                    break
        return chosen

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        for _ in range(self.steps):
            rand = rng.choice(len(self.place_imgs), size=self.P, replace=False)
            batch = [i for p in rand for i in self._images(rng, p)]
            batch += [self.n_images + i for p in self._clique_places(rng) for i in self._images(rng, p)]
            yield batch


# --------------------------------------------------------------------------- model adapters

def trainable_modules(method, model, n_blocks):
    if method == "megaloc":
        bb = model.backbone
        return [*bb.blocks[-n_blocks:], bb.norm, model.aggregator]
    bb = model.backbone.model  # SALAD's DINOv2 wrapper already runs the frozen blocks under no_grad
    assert model.backbone.num_trainable_blocks == n_blocks
    return [*bb.blocks[-n_blocks:], bb.norm, model.aggregator]


def enable_checkpointing(blocks):
    """Recompute the trainable blocks in backward (saves VRAM on 8 GB GPUs; state_dict keys unchanged)."""
    from torch.utils.checkpoint import checkpoint

    for blk in blocks:
        blk.forward = (lambda f: (lambda x: checkpoint(f, x, use_reentrant=False)))(blk.forward)


def megaloc_train_forward(model, x, n_blocks):
    """MegaLoc.forward with the first blocks frozen and run without autograd (as SALAD's DINOv2 does)."""
    bb = model.backbone
    B, _, H, W = x.shape
    with torch.no_grad():
        t = bb.patch_embed(x)
        t = torch.cat((bb.cls_token.expand(B, -1, -1), t), dim=1)
        t = t + bb.interpolate_pos_encoding(t, H, W)
        for blk in bb.blocks[:-n_blocks]:
            t = blk(t)
    t = t.detach()
    for blk in bb.blocks[-n_blocks:]:
        t = blk(t)
    t = bb.norm(t)
    cls, patches = t[:, 0], t[:, 1:]
    feats = patches.reshape(B, H // 14, W // 14, bb.embed_dim).permute(0, 3, 1, 2)
    return model.l2norm(model.aggregator((feats, cls)))


# --------------------------------------------------------------------------- loss

class BranchLoss:
    def __init__(self, geo_sep):
        from pytorch_metric_learning import losses, miners
        from pytorch_metric_learning.distances import CosineSimilarity, DotProductSimilarity

        self.loss = losses.MultiSimilarityLoss(alpha=1.0, beta=50, base=0.0, distance=DotProductSimilarity())
        self.miner = miners.MultiSimilarityMiner(epsilon=0.1, distance=CosineSimilarity())
        self.geo_sep = geo_sep

    def __call__(self, desc, labels, xy):
        desc = desc.float()
        a1, p, a2, n = self.miner(desc, labels)
        if self.geo_sep > 0 and len(a2):
            keep = torch.linalg.norm(xy[a2] - xy[n], dim=1) >= self.geo_sep
            a2, n = a2[keep], n[keep]
        mined = len(torch.unique(torch.cat([a1, a2])))
        return self.loss(desc, labels, (a1, p, a2, n)), mined


# --------------------------------------------------------------------------- main

def validate(model, val):
    if val is None:
        return {"R@1": float("nan"), "R@5": float("nan"), "R@10": float("nan")}
    q = encode(model, val["q"].image_path, batch_size=32, desc="val q")
    d = encode(model, val["d"].image_path, batch_size=32, desc="val db")
    return gps_recall(q, d, val["q"], val["d"])


def place_descriptors(model, df, seed):
    reps = df.groupby("place_code").sample(1, random_state=seed).sort_values("place_code")
    t0 = time.time()
    desc = encode(model, reps.image_path, batch_size=48, size=IMAGE_SIZE, desc="mine")
    print(f"place descriptors {desc.shape} in {time.time() - t0:.0f}s", flush=True)
    return torch.from_numpy(desc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["cliquemining", "megaloc"])
    ap.add_argument("--init", type=Path, help="start from this checkpoint instead of the official weights")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=500, help="optimizer steps per epoch")
    ap.add_argument("--places", type=int, default=16, help="places per branch (2 branches per batch)")
    ap.add_argument("--imgs-per-place", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--end-factor", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=9.5e-9)
    ap.add_argument("--train-size", type=int, default=224)
    ap.add_argument("--trainable-blocks", type=int, default=4)
    ap.add_argument("--geo-sep", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-checkpointing", action="store_true", help="disable activation checkpointing")
    ap.add_argument("--debug", action="store_true", help="skip validation, mine 2000 places (pipeline test)")
    args = ap.parse_args()
    out = args.out or BENCH / "finetune" / f"{args.model}_lr{args.lr:g}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = pd.read_csv(DATA / "train_split.csv", dtype={"image_id": str, "sequence_id": str})
    if args.debug:
        keep = train.place_id.drop_duplicates().sample(2000, random_state=args.seed)
        train = train[train.place_id.isin(keep)].reset_index(drop=True)
    train["place_code"] = pd.factorize(train.place_id, sort=True)[0]
    val = None if args.debug else {"q": read_split("val_queries"), "d": read_split("val_database")}
    print(f"train {len(train)} images, {train.place_code.nunique()} places", flush=True)

    model = load_model(args.model, args.init)
    for p in model.parameters():
        p.requires_grad_(False)
    modules = trainable_modules(args.model, model, args.trainable_blocks)
    params = [p for m in modules for p in m.parameters()]
    if not args.no_checkpointing:
        enable_checkpointing(modules[: args.trainable_blocks])
    for p in params:
        p.requires_grad_(True)
    print(f"trainable params {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    forward = ((lambda x: megaloc_train_forward(model, x, args.trainable_blocks)) if args.model == "megaloc"
               else model)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * args.steps
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, args.end_factor, total_iters=total)
    scaler = torch.amp.GradScaler("cuda")
    criterion = BranchLoss(args.geo_sep)

    sampler = CliqueBatchSampler(train, args.places, args.imgs_per_place, args.steps, args.geo_sep, args.seed)
    loader = DataLoader(TrainImages(train, args.train_size), batch_sampler=sampler, num_workers=args.num_workers,
                        pin_memory=True, persistent_workers=False, prefetch_factor=2)
    # Non-persistent: training workers exit before mining/validation start their own (Windows commit limit).

    history_path = out / "history.csv"
    fields = ["epoch", "loss", "loss_random", "loss_clique", "mined_frac", "lr", "R@1", "R@5", "R@10",
              "train_min", "reject_frac"]
    with history_path.open("w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    def log(row):
        with history_path.open("a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print(json.dumps(row), flush=True)

    best = validate(model, val)
    best_epoch = 0
    log({"epoch": 0, **best})
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "val": best, "config": vars(args) | {
        "init": str(args.init), "out": str(out)}}, out / "best.pt")

    for epoch in range(1, args.epochs + 1):
        model.eval()
        sampler.epoch = epoch
        sampler.place_desc = place_descriptors(model, train, args.seed + epoch)
        torch.cuda.empty_cache()
        model.train()
        t0 = time.time()
        stats = {"loss": [], "loss_random": [], "loss_clique": [], "mined": []}
        for step, (images, labels, xy, branch) in enumerate(loader, 1):
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            xy, branch = xy.cuda(non_blocking=True), branch.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                desc = forward(images)
            losses = []
            for b in (0, 1):
                m = branch == b
                loss_b, mined = criterion(desc[m], labels[m], xy[m])
                losses.append(loss_b)
                stats["mined"].append(mined / int(m.sum()))
            loss = losses[0] + losses[1]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss {loss.item()} at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            stats["loss"].append(loss.item())
            stats["loss_random"].append(losses[0].item())
            stats["loss_clique"].append(losses[1].item())
            if step % 50 == 0:
                rate = step / (time.time() - t0)
                print(f"epoch {epoch} step {step}/{args.steps} loss {np.mean(stats['loss'][-50:]):.4f} "
                      f"(rand {np.mean(stats['loss_random'][-50:]):.4f} clique {np.mean(stats['loss_clique'][-50:]):.4f})"
                      f" mined {np.mean(stats['mined'][-50:]):.2f} | {rate:.2f} it/s, "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        train_min = (time.time() - t0) / 60
        sampler.place_desc = None
        torch.cuda.empty_cache()
        model.eval()
        metrics = validate(model, val)
        log({"epoch": epoch, "loss": np.mean(stats["loss"]), "loss_random": np.mean(stats["loss_random"]),
             "loss_clique": np.mean(stats["loss_clique"]), "mined_frac": np.mean(stats["mined"]),
             "lr": scheduler.get_last_lr()[0], **metrics, "train_min": round(train_min, 1),
             "reject_frac": sampler.stats["clique_rejected"] / max(1, sampler.stats["clique_draws"])})
        if metrics["R@1"] > best["R@1"]:
            best, best_epoch = metrics, epoch
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val": metrics,
                        "config": vars(args) | {"init": str(args.init), "out": str(out)}}, out / "best.pt")
            print(f"new best R@1 {metrics['R@1']:.1f} at epoch {epoch}", flush=True)

    summary = {"best_epoch": best_epoch, "best_val": best, "out": str(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
