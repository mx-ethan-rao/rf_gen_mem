"""
Evaluate a single DP-SGD checkpoint: FID (train/val/full) + MIA AUC.

Edit the CONFIG section below before running.
"""

import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image, make_grid
from rectified_flow_pytorch import RectifiedFlow, Unet
from opacus.validators import ModuleValidator
import numpy as np
import io
from PIL import Image
import random
import os
import pandas as pd
from torchmetrics.image.fid import FrechetInceptionDistance
from sklearn.metrics import roc_auc_score
import time

# -----------------------------------------------------------------------------
# Configuration — edit before running
# -----------------------------------------------------------------------------
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_dpsgd_eps10/checkpoint.200000.pt'
DATA_ROOT       = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE      = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

FID_SAMPLES = 5000
BATCH_SIZE  = 64
ATTACK_T    = 0.5
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
# -----------------------------------------------------------------------------


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        return img


def get_complexity_scores(images_tensor):
    """JPEG-size complexity. Input in [-1, 1]."""
    imgs_uint8 = ((images_tensor * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()
    scores = []
    for i in range(imgs_uint8.shape[0]):
        buf = io.BytesIO()
        Image.fromarray(imgs_uint8[i].permute(1, 2, 0).numpy()).save(buf, format='JPEG', quality=85)
        scores.append(len(buf.getvalue()))
    return torch.tensor(scores, dtype=torch.float)


@torch.no_grad()
def calculate_mia_auc(vector_field, train_loader, val_loader, device, t_val):
    vector_field.eval()
    t0 = time.time()

    def get_scores(loader):
        mse_list, comp_list = [], []
        for x in loader:
            x = x.to(device)
            B = x.shape[0]
            v_pred_total = torch.zeros_like(x)
            for _ in range(5):
                t_batch  = torch.ones(B, device=device) * t_val
                epsilon  = torch.randn_like(x)
                x_t      = t_batch.view(-1, 1, 1, 1) * x + (1 - t_batch.view(-1, 1, 1, 1)) * epsilon
                v_pred_total += vector_field(x_t, t_batch)
            v_pred = v_pred_total / 5
            mse_list.extend((x - v_pred).pow(2).mean(dim=[1, 2, 3]).cpu().numpy())
            comp_list.extend(get_complexity_scores(x).numpy())
        return np.array(mse_list), np.array(comp_list)

    print("   [MIA] Scoring train set...")
    tr_mse,  tr_comp  = get_scores(train_loader)
    print("   [MIA] Scoring val set...")
    val_mse, val_comp = get_scores(val_loader)

    tr_cal  = tr_mse  / tr_comp
    val_cal = val_mse / val_comp

    y_true  = np.concatenate([np.ones(len(tr_cal)),  np.zeros(len(val_cal))])
    y_score = -np.concatenate([tr_cal, val_cal])
    auc = roc_auc_score(y_true, y_score)
    print(f"   [MIA] Done in {time.time() - t0:.1f}s  AUC={auc:.4f}")
    return auc


def main():
    seed_everything(42)
    t_start = time.time()

    # ── Output dirs ───────────────────────────────────────────────────────────
    stats_dir = os.path.join(os.path.dirname(CHECKPOINT_PATH), 'statistics')
    img_dir   = os.path.join(stats_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    ckpt_stem = os.path.splitext(os.path.basename(CHECKPOINT_PATH))[0]
    csv_path  = os.path.join(stats_dir, f'{ckpt_stem}_metrics.csv')

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[Log] Loading datasets...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    full_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True, transform=transform)

    split      = np.load(SPLIT_FILE)
    train_idxs = split['mia_train_idxs'].tolist()
    val_idxs   = split['mia_eval_idxs'].tolist()

    loader_mia_train = DataLoader(
        DropLabelsDataset(Subset(full_dataset, train_idxs)),
        batch_size=BATCH_SIZE, shuffle=False)
    loader_mia_val = DataLoader(
        DropLabelsDataset(Subset(full_dataset, val_idxs)),
        batch_size=BATCH_SIZE, shuffle=False)

    def get_real_uint8(dataset, n):
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        bufs = []
        for x, _ in loader:
            bufs.append(((x * 0.5 + 0.5) * 255).clamp(0, 255).byte())
            if sum(len(b) for b in bufs) >= n:
                break
        return torch.cat(bufs)[:n]

    print("[Log] Pre-loading real images for FID...")
    t_fid_pre = time.time()
    real_train_u8 = get_real_uint8(Subset(full_dataset, train_idxs), FID_SAMPLES)
    real_val_u8   = get_real_uint8(Subset(full_dataset, val_idxs),   FID_SAMPLES)
    real_full_u8  = get_real_uint8(full_dataset, FID_SAMPLES)
    print(f"[Log] FID pre-load: {time.time() - t_fid_pre:.1f}s")

    # ── Model (must match train_rf_dpsgd.py architecture) ────────────────────
    print("[Log] Initialising model...")
    raw_unet = Unet(
        dim=128, dim_mults=(1, 2, 2, 2), channels=3,
        flash_attn=False, dropout=0.1, num_residual_streams=1,
    )
    raw_unet = ModuleValidator.fix(raw_unet)
    rf_model = RectifiedFlow(raw_unet, data_shape=(3, 32, 32)).to(DEVICE)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    print(f"[Log] Loading checkpoint: {CHECKPOINT_PATH}")
    pkg = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

    # Prefer EMA weights; fall back to raw model weights
    if 'ema_model' in pkg and pkg['ema_model'] is not None:
        rf_model.model.load_state_dict(pkg['ema_model'], strict=True)
        print(f"   Loaded EMA weights  (saved ε={pkg.get('epsilon', '?')})")
    elif 'model' in pkg:
        rf_model.model.load_state_dict(pkg['model'], strict=True)
        print("   Loaded raw model weights (no EMA found)")
    else:
        raise RuntimeError("Checkpoint has neither 'ema_model' nor 'model' key.")

    step    = pkg.get('step', 0)
    epsilon = pkg.get('epsilon', float('nan'))

    # ── Generate samples ──────────────────────────────────────────────────────
    print(f"[Log] Generating {FID_SAMPLES} samples...")
    t_gen = time.time()
    rf_model.eval()
    z0 = torch.randn(FID_SAMPLES, 3, 32, 32, device=DEVICE)
    fake_batches = []
    for z_batch in DataLoader(z0, batch_size=BATCH_SIZE):
        with torch.no_grad():
            imgs = rf_model.sample(noise=z_batch, steps=50, data_shape=(3, 32, 32))
            fake_batches.append((imgs * 255).clamp(0, 255).byte().cpu())
    fake_u8 = torch.cat(fake_batches)
    print(f"[Log] Sampling: {time.time() - t_gen:.1f}s")

    save_image(make_grid(fake_u8[:16].float() / 255.0, nrow=4),
               os.path.join(img_dir, f'step_{step}.png'))

    # ── FID ───────────────────────────────────────────────────────────────────
    print("[Log] Computing FID...")
    t_fid = time.time()
    fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(DEVICE)

    def compute_fid(real_u8, fake_u8):
        fid_metric.reset()
        for i in range(0, len(real_u8), BATCH_SIZE):
            fid_metric.update(real_u8[i:i+BATCH_SIZE].to(DEVICE), real=True)
        for i in range(0, len(fake_u8), BATCH_SIZE):
            fid_metric.update(fake_u8[i:i+BATCH_SIZE].to(DEVICE), real=False)
        return fid_metric.compute().item()

    fid_train = compute_fid(real_train_u8, fake_u8)
    fid_val   = compute_fid(real_val_u8,   fake_u8)
    fid_full  = compute_fid(real_full_u8,  fake_u8)
    print(f"[Log] FID: {time.time() - t_fid:.1f}s")

    # ── MIA ───────────────────────────────────────────────────────────────────
    print("[Log] Computing MIA AUC...")
    auc = calculate_mia_auc(rf_model.model, loader_mia_train, loader_mia_val, DEVICE, ATTACK_T)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Checkpoint : {CHECKPOINT_PATH}")
    print(f"Step       : {step}")
    print(f"Epsilon (ε): {epsilon}")
    print(f"FID (train): {fid_train:.2f}")
    print(f"FID (val)  : {fid_val:.2f}")
    print(f"FID (full) : {fid_full:.2f}")
    print(f"MIA AUC    : {auc:.4f}")
    print(f"Total time : {time.time() - t_start:.1f}s")
    print(f"{'='*60}\n")

    pd.DataFrame([{
        'step': step, 'epsilon': epsilon,
        'fid_train': fid_train, 'fid_val': fid_val, 'fid_full': fid_full,
        'auc': auc,
    }]).to_csv(csv_path, index=False)
    print(f"Saved → {csv_path}")


if __name__ == '__main__':
    main()
