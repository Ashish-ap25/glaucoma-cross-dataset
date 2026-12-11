"""
Shared pipeline: Cross-Dataset Generalization of Deep Learning Models for Glaucoma Detection.
Data -> model -> training -> validation predictions.  TEST SPLITS ARE NEVER TOUCHED HERE.
v3: supports full-image (FULL_v1) inputs via cfg['table'].
"""
import gc, json, math, os, random, time, warnings
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PROJECT_DIR = Path(r"C:\Glaucoma_Detection")
EXP_ROOT = PROJECT_DIR / "Experiments_HighRes"
ROI_TABLE_PATH = EXP_ROOT / "reports" / "roi_v1_metadata_final_4ds.csv"
FULL_TABLE_PATH = EXP_ROOT / "reports" / "full_v1_metadata_4ds.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PRETRAINED = {
    "ResNet50": "resnet50.tv_in1k",
    "DenseNet121": "densenet121.tv_in1k",
    "EfficientNet-B0": "efficientnet_b0.ra_in1k",
    "ConvNeXt-Tiny": "convnext_tiny.fb_in1k",
    "MobileNetV3-Large": "mobilenetv3_large_100.ra_in1k",
}
NEEDS_CKPT = {"DenseNet121", "ConvNeXt-Tiny"}

DEFAULT_CFG = dict(resolution=384, batch_size=16, max_epochs=50, min_epochs=10, patience=10,
                   lr=1e-4, weight_decay=1e-4, warmup_epochs=2, label_col="label",
                   limit_train=None, limit_val=None, table=None)

TRAIN_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Affine(scale=(0.95, 1.05), translate_percent=(-0.03, 0.03), rotate=(-15, 15),
             border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
])


def cap_gpu_memory(headroom_gb=0.30, max_fraction=0.80):
    gc.collect(); torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    limit = min(free - headroom_gb * 1024**3, max_fraction * total)
    torch.cuda.set_per_process_memory_fraction(limit / total, 0)
    return limit / 1024**3


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_roi_table():
    return pd.read_csv(ROI_TABLE_PATH)


def auc_metrics(y, scores):
    y = (np.asarray(y) >= 0.5).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y, scores), average_precision_score(y, scores)


def _subset(df, n, seed):
    df = df.reset_index(drop=True)
    if n is None or n >= len(df):
        return df
    sub, _ = train_test_split(df, train_size=n, stratify=(df["label"] >= 0.5).astype(int),
                              random_state=seed)
    return sub.reset_index(drop=True)


def cache_path(path, size):
    """.../ROI_v1/... or .../FULL_v1/...  ->  .../<same>_cache{size}/..."""
    parts = Path(str(path).replace("\\", "/")).parts
    return PROJECT_DIR / Path(*[f"{p}_cache{size}" if p in ("ROI_v1", "FULL_v1") else p for p in parts])


def build_cache(table, size, overwrite=False):
    made = 0
    for rp in table["roi_path"]:
        out = cache_path(rp, size)
        if out.exists() and not overwrite:
            continue
        img = cv2.imread(str(PROJECT_DIR / rp), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Cannot read {rp}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
        made += 1
    return made


class ROIDataset(Dataset):
    """Image at `size` px (from cache if present) -> (augment) -> normalised tensor."""
    def __init__(self, df, size, augment=None, label_col="label", preload=True):
        self.df = df.reset_index(drop=True)
        self.size, self.augment, self.label_col = size, augment, label_col
        self.images = [self._read(i) for i in range(len(self.df))] if preload else None

    def __len__(self):
        return len(self.df)

    def _read(self, i):
        rp = self.df.at[i, "roi_path"]
        cp = cache_path(rp, self.size)
        if cp.exists():
            img = cv2.imread(str(cp), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(PROJECT_DIR / rp), cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"Cannot read {rp} (and no cache at {cp})")
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def load_rgb(self, i):
        return self.images[i] if self.images is not None else self._read(i)

    def __getitem__(self, i):
        img = self.load_rgb(i)
        if self.augment is not None:
            img = self.augment(image=img)["image"]
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x.transpose(2, 0, 1).copy())
        y = torch.tensor(float(self.df.at[i, self.label_col]), dtype=torch.float32)
        return x, y, i


def make_loader(df, cfg, train, seed, preload=True):
    ds = ROIDataset(df, cfg["resolution"], TRAIN_AUG if train else None, cfg["label_col"],
                    preload=preload)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=train, drop_last=train,
                      num_workers=0, pin_memory=True, generator=g)


def build_model(name, pretrained=True):
    model = timm.create_model(PRETRAINED[name], pretrained=pretrained, num_classes=1)
    head = model.get_classifier()
    torch.nn.init.normal_(head.weight, mean=0.0, std=0.01)
    torch.nn.init.zeros_(head.bias)
    if name in NEEDS_CKPT:
        model.set_grad_checkpointing(True)
    return model.to(DEVICE)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    logits, labels, idx = [], [], []
    for x, y, i in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x.to(DEVICE, non_blocking=True)).float().squeeze(1)
        logits.append(out.cpu()); labels.append(y); idx.append(i)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(idx).numpy()


def train_one_run(model_name, source, seed, run_tag, cfg=None, overwrite=False, verbose=True):
    """Train on source/train, select best epoch on source/val (AUROC). Never reads test."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    run_id = f"{run_tag}_{source}_{model_name}_s{seed}"
    dirs = {k: EXP_ROOT / k for k in ["checkpoints", "logs", "predictions"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    ckpt_final = dirs["checkpoints"] / f"{run_id}.pth"
    ckpt_partial = dirs["checkpoints"] / f"{run_id}.partial.pth"
    summary_path = dirs["logs"] / f"{run_id}_summary.json"
    if ckpt_final.exists() and summary_path.exists() and not overwrite:
        print(f"[skip] {run_id} already completed")
        return json.loads(summary_path.read_text())

    set_seed(seed)
    table = pd.read_csv(cfg["table"]) if cfg.get("table") else load_roi_table()
    tr = _subset(table[(table.dataset == source) & (table.split == "train")], cfg["limit_train"], seed)
    va = _subset(table[(table.dataset == source) & (table.split == "val")], cfg["limit_val"], seed)
    y_tr = tr[cfg["label_col"]].values
    pos_weight = float((y_tr < 0.5).sum() / max((y_tr >= 0.5).sum(), 1))
    train_loader = make_loader(tr, cfg, True, seed)
    val_loader = make_loader(va, cfg, False, seed)

    model = build_model(model_name)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    total, warm = cfg["max_epochs"] * steps, max(1, cfg["warmup_epochs"] * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
    torch.cuda.reset_peak_memory_stats()

    if verbose:
        print(f"\n=== {run_id} | train {len(tr)} | val {len(va)} | pos_weight {pos_weight:.2f} | "
              f"ckpt {'ON' if model_name in NEEDS_CKPT else 'OFF'} | {cfg['resolution']} px ===")

    history, best_auc, best_epoch, t_start = [], -np.inf, 0, time.time()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train(); t0 = time.time()
        losses, tr_logits, tr_y = [], [], []
        for x, y, _ in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x)
            loss = crit(out.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{run_id}: non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            tr_logits.append(out.detach().float().squeeze(1).cpu()); tr_y.append(y.squeeze(1).cpu())
        tr_auc, _ = auc_metrics(torch.cat(tr_y).numpy(), torch.cat(tr_logits).numpy())

        v_logits, v_y, _ = predict(model, val_loader)
        v_loss = F.binary_cross_entropy_with_logits(torch.tensor(v_logits), torch.tensor(v_y)).item()
        v_auc, v_ap = auc_metrics(v_y, v_logits)
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), train_auroc_aug=tr_auc,
                            val_loss=v_loss, val_auroc=v_auc, val_auprc=v_ap,
                            lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1)))
        pd.DataFrame(history).to_csv(dirs["logs"] / f"{run_id}_history.csv", index=False)

        score = -np.inf if np.isnan(v_auc) else v_auc
        improved = score > best_auc + 1e-4
        if improved:
            best_auc, best_epoch = score, epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_auroc": v_auc,
                        "config": cfg, "model_name": model_name,
                        "pretrained_tag": PRETRAINED[model_name], "source": source,
                        "seed": seed, "run_id": run_id}, ckpt_partial)
        if verbose:
            h = history[-1]
            print(f"{epoch:3d} {h['train_loss']:8.4f} {h['train_auroc_aug']:7.3f} {v_loss:8.4f} "
                  f"{v_auc:7.3f} {v_ap:6.3f} {h['lr']:9.2e} {h['sec']:5.0f}{'  *' if improved else ''}")
        if epoch >= cfg["min_epochs"] and epoch - best_epoch >= cfg["patience"]:
            if verbose:
                print(f"Early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    if not ckpt_partial.exists():
        raise RuntimeError(f"{run_id}: no checkpoint was saved")
    ckpt = torch.load(ckpt_partial, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    v_logits, v_y, v_idx = predict(model, val_loader)
    pred = va.iloc[v_idx][["dataset", "image_id", "label", "device"]].copy()
    pred["logit"], pred["prob"] = v_logits, 1 / (1 + np.exp(-v_logits))
    pred.to_csv(dirs["predictions"] / f"{run_id}_val.csv", index=False)
    ckpt_partial.replace(ckpt_final)

    summary = dict(run_id=run_id, model=model_name, pretrained_tag=PRETRAINED[model_name],
                   source=source, seed=seed, best_epoch=best_epoch,
                   best_val_auroc=round(float(best_auc), 4),
                   val_auroc_recomputed=round(float(auc_metrics(v_y, v_logits)[0]), 4),
                   epochs_run=len(history), minutes=round((time.time() - t_start) / 60, 1),
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                   n_train=len(tr), n_val=len(va), pos_weight=round(pos_weight, 3),
                   grad_ckpt=model_name in NEEDS_CKPT, config=cfg,
                   torch=torch.__version__, timm=timm.__version__)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    del model, opt, scaler
    gc.collect(); torch.cuda.empty_cache()
    return summary