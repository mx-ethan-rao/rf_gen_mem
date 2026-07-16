import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, spearmanr
import io
from PIL import Image
import random
import os

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_AVAILABLE = True
except ImportError:
    HEIC_AVAILABLE = False
    print("Warning: pillow-heif not installed — HEIC skipped. Install: pip install pillow-heif")

# --- Configuration ---
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/IMNT64_centered/IMNT64_centered_rf.pt'
DATA_ROOT = '/cranberry/ethanrao/RF/IMNT64/data1'

ATTACK_T = 0.30
BATCH_SIZE = 128
N_SAMPLES = 2000
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IF_REFLOW = False

# ImageNet normalization stats (CPU tensors for use in get_complexity_scores)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

FORMATS = ['jpeg', 'png', 'webp', 'jpeg2000'] + (['heic'] if HEIC_AVAILABLE else [])


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_tpr_at_fpr(y_true, y_scores, target_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    return np.interp(target_fpr, fpr, tpr)


class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        return img


def get_complexity_scores(images_tensor):
    """
    Returns image complexity via file size for each active format:
      jpeg     : lossy DCT,       q=85
      png      : lossless LZ77
      webp     : lossy,           q=85
      jpeg2000 : lossy wavelet,   10:1 compression ratio (irreversible ICT)
      heic     : lossy HEVC,      q=85  (requires pillow-heif)
    images_tensor: [B, 3, 64, 64] normalized with ImageNet mean/std
    Returns dict {fmt: float Tensor[B]} for fmt in FORMATS.
    """
    sizes = {fmt: [] for fmt in FORMATS}
    imgs_uint8 = ((images_tensor.cpu() * STD + MEAN) * 255).clamp(0, 255).byte()

    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(img_np)

        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=85)
        sizes['jpeg'].append(len(buf.getvalue()))

        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        sizes['png'].append(len(buf.getvalue()))

        buf = io.BytesIO()
        pil_img.save(buf, format='WEBP', quality=85)
        sizes['webp'].append(len(buf.getvalue()))

        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG2000', quality_mode='rates',
                     quality_layers=[10], irreversible=True)
        sizes['jpeg2000'].append(len(buf.getvalue()))

        if HEIC_AVAILABLE:
            buf = io.BytesIO()
            pil_img.save(buf, format='HEIF', quality=85)
            sizes['heic'].append(len(buf.getvalue()))

    dev = images_tensor.device
    return {fmt: torch.tensor(sizes[fmt], device=dev, dtype=torch.float) for fmt in FORMATS}


@torch.no_grad()
def compute_calibrated_score(model, dataloader, device, t_val):
    """
    Returns:
      mc_mse   : np.array [N]
      naive     : np.array [N]
      complexity: dict {fmt: np.array [N]}
      calibrated: dict {fmt: np.array [N]}
    """
    model.eval()
    mc_mse_scores = []
    naive_scores = []
    complexity_acc = {fmt: [] for fmt in FORMATS}
    calibrated_acc = {fmt: [] for fmt in FORMATS}

    print(f"Running Complexity-Calibrated Attack (t={t_val})...")

    for x in tqdm(dataloader, total=len(dataloader)):
        x = x.to(device)
        B = x.shape[0]

        # MC estimate of vector-field MSE
        n_mc = 5
        v_pred_total = torch.zeros_like(x)
        for _ in range(n_mc):
            epsilon = torch.randn_like(x)
            t_batch = torch.full((B,), t_val, device=device)
            t_exp = t_batch.view(-1, 1, 1, 1)
            x_t = t_exp * x + (1 - t_exp) * epsilon
            v_pred_total += model(x_t, t_batch)
        v_pred = v_pred_total / n_mc
        mse = (x - v_pred).pow(2).mean(dim=[1, 2, 3])

        # Complexity for all formats
        comp = get_complexity_scores(x)
        for fmt in FORMATS:
            complexity_acc[fmt].extend(comp[fmt].cpu().numpy())
            calibrated_acc[fmt].extend((mse / comp[fmt]).cpu().numpy())

        # Naive single-sample MSE
        epsilon = torch.randn_like(x)
        t_batch = torch.full((B,), t_val, device=device)
        t_exp = t_batch.view(-1, 1, 1, 1)
        x_t = t_exp * x + (1 - t_exp) * epsilon
        v_pred = model(x_t, t_batch)
        x_recon = v_pred + epsilon
        naive_mse = (x - x_recon).pow(2).mean(dim=[1, 2, 3])

        mc_mse_scores.extend(mse.cpu().numpy())
        naive_scores.extend(naive_mse.cpu().numpy())

    return {
        'mc_mse':    np.array(mc_mse_scores),
        'naive':      np.array(naive_scores),
        'complexity': {fmt: np.array(complexity_acc[fmt]) for fmt in FORMATS},
        'calibrated': {fmt: np.array(calibrated_acc[fmt]) for fmt in FORMATS},
    }


def main():
    seed_everything(42)

    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    base_model = Unet(
        dim=192,
        dim_mults=(1, 2, 3, 4),
        num_residual_streams=3,
        channels=3,
        flash_attn=True,
        dropout=0.1,
        attn_dim_head=64,
        attn_heads=4,
        full_attn=(False, False, True, True),
    )
    rf_model = RectifiedFlow(base_model)
    if IF_REFLOW:
        rf_model = Reflow(rf_model)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    rf_model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint, strict=True)
    rf_model.to(DEVICE)
    model_vector_field = rf_model.model.model if IF_REFLOW else rf_model.model

    transform = transforms.Compose([
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    train_dataset = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, 'train'), transform=transform)
    val_dataset   = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, 'val'),   transform=transform)
    train_loader  = DataLoader(DropLabelsDataset(train_dataset), batch_size=BATCH_SIZE, shuffle=False)
    val_loader    = DataLoader(DropLabelsDataset(val_dataset),   batch_size=BATCH_SIZE, shuffle=False)

    tr = compute_calibrated_score(model_vector_field, train_loader, DEVICE, ATTACK_T)
    va = compute_calibrated_score(model_vector_field, val_loader,   DEVICE, ATTACK_T)

    y_true = np.concatenate([np.ones(len(tr['mc_mse'])), np.zeros(len(va['mc_mse']))])

    # Baseline scores
    scores_raw   = -np.concatenate([tr['mc_mse'], va['mc_mse']])
    scores_naive = -np.concatenate([tr['naive'],   va['naive']])
    auc_raw   = roc_auc_score(y_true, scores_raw)
    auc_naive = roc_auc_score(y_true, scores_naive)
    tpr_raw   = compute_tpr_at_fpr(y_true, scores_raw)
    tpr_naive = compute_tpr_at_fpr(y_true, scores_naive)

    print("\n" + "="*60)
    print(f"MIA Results — ImageNet64  (t={ATTACK_T})")
    print("="*60)
    print(f"{'Method':<28} {'AUC':>7}  {'TPR@1%FPR':>10}")
    print("-"*60)
    print(f"{'MC MSE':<28} {auc_raw:>7.4f}  {tpr_raw:>10.4f}")
    print(f"{'Naive MSE':<28} {auc_naive:>7.4f}  {tpr_naive:>10.4f}")

    auc_cal  = {}
    tpr_cal  = {}
    auc_comp = {}
    tpr_comp = {}

    for fmt in FORMATS:
        scores_cal  = -np.concatenate([tr['calibrated'][fmt], va['calibrated'][fmt]])
        scores_comp =  np.concatenate([tr['complexity'][fmt], va['complexity'][fmt]])
        auc_cal[fmt]  = roc_auc_score(y_true, scores_cal)
        tpr_cal[fmt]  = compute_tpr_at_fpr(y_true, scores_cal)
        auc_comp[fmt] = roc_auc_score(y_true, scores_comp)
        tpr_comp[fmt] = compute_tpr_at_fpr(y_true, scores_comp)
        print(f"{'Calibrated / ' + fmt.upper():<28} {auc_cal[fmt]:>7.4f}  {tpr_cal[fmt]:>10.4f}")
        print(f"{'  Complexity bias (' + fmt.upper() + ')':<28} {auc_comp[fmt]:>7.4f}  {tpr_comp[fmt]:>10.4f}  (should ~ 0.5)")

    print("="*60)

    # --- Correlation Analysis ---
    print("\n" + "="*60)
    print("Correlation: Complexity vs Raw MSE")
    print("="*60)
    print(f"{'Format':<8}  {'Train Pearson':>14}  {'Train Spearman':>15}  {'Val Pearson':>12}  {'Val Spearman':>12}")
    print("-"*60)
    for fmt in FORMATS:
        p_tr, _ = pearsonr(tr['complexity'][fmt], tr['mc_mse'])
        s_tr, _ = spearmanr(tr['complexity'][fmt], tr['mc_mse'])
        p_va, _ = pearsonr(va['complexity'][fmt], va['mc_mse'])
        s_va, _ = spearmanr(va['complexity'][fmt], va['mc_mse'])
        print(f"{fmt.upper():<8}  {p_tr:>14.4f}  {s_tr:>15.4f}  {p_va:>12.4f}  {s_va:>12.4f}")
    print("="*60)

    # --- Beta Analysis: log(MSE) ~ β·log(complexity) ---
    print("\n" + "="*60)
    print("Log-space slope β: log(MSE) = β·log(complexity) + c")
    print("β≈1 → division calibration valid;  β<1 → over-correction;  β>1 → under-correction")
    print("="*60)
    print(f"{'Format':<10}  {'β (train)':>10}  {'β (val)':>10}")
    print("-"*60)

    betas = {}
    for fmt in FORMATS:
        log_c_tr = np.log(tr['complexity'][fmt]).reshape(-1, 1)
        log_m_tr = np.log(tr['mc_mse'])
        log_c_va = np.log(va['complexity'][fmt]).reshape(-1, 1)
        log_m_va = np.log(va['mc_mse'])

        beta_tr = LinearRegression().fit(log_c_tr, log_m_tr).coef_[0]
        beta_va = LinearRegression().fit(log_c_va, log_m_va).coef_[0]
        betas[fmt] = (beta_tr, beta_va)
        print(f"{fmt.upper():<10}  {beta_tr:>10.4f}  {beta_va:>10.4f}")
    print("="*60)

    # --- Residual Calibration ---
    print("\n" + "="*60)
    print("Residual Calibration AUC (log-space regression residual)")
    print("="*60)
    print(f"{'Method':<28} {'AUC':>7}  {'TPR@1%FPR':>10}")
    print("-"*60)
    print(f"{'Raw MSE':<28} {auc_raw:>7.4f}  {tpr_raw:>10.4f}")

    for fmt in FORMATS:
        log_c_tr = np.log(tr['complexity'][fmt]).reshape(-1, 1)
        log_c_va = np.log(va['complexity'][fmt]).reshape(-1, 1)
        log_m_tr = np.log(tr['mc_mse'])
        log_m_va = np.log(va['mc_mse'])

        reg = LinearRegression().fit(log_c_tr, log_m_tr)
        resid_tr = log_m_tr - reg.predict(log_c_tr)
        resid_va = log_m_va - reg.predict(log_c_va)

        scores_resid = -np.concatenate([resid_tr, resid_va])
        auc_resid = roc_auc_score(y_true, scores_resid)
        tpr_resid = compute_tpr_at_fpr(y_true, scores_resid)
        delta = auc_resid - auc_raw
        print(f"{'Residual / ' + fmt.upper():<28} {auc_resid:>7.4f}  {tpr_resid:>10.4f}  (Δ={delta:+.4f})")
    print("="*60)

    # --- Scatter plots: one row per format, col0=complexity vs calibrated, col1=complexity vs raw MSE ---
    fig, axes = plt.subplots(len(FORMATS), 2, figsize=(12, 4 * len(FORMATS)))
    fig.suptitle(f'ImageNet64 — Compression Complexity vs MSE  (t={ATTACK_T})', fontsize=14)

    for row, fmt in enumerate(FORMATS):
        for col, (score_tr, score_va, ylabel) in enumerate([
            (tr['calibrated'][fmt], va['calibrated'][fmt], r'$T_{\mathrm{mc\_cal}}$'),
            (tr['mc_mse'],         va['mc_mse'],         r'$T_{\mathrm{mc}}$'),
        ]):
            ax = axes[row, col]
            comp_tr = tr['complexity'][fmt]
            comp_va = va['complexity'][fmt]

            all_scores = np.concatenate([score_tr, score_va])
            thresh = np.percentile(all_scores, 99.99)
            mask_tr = score_tr <= thresh
            mask_va = score_va <= thresh

            ax.scatter(comp_tr[mask_tr], score_tr[mask_tr], alpha=0.3, s=4,
                       label=r'$\mathcal{D}_{\mathrm{train}}$', color='blue', rasterized=True)
            ax.scatter(comp_va[mask_va], score_va[mask_va], alpha=0.3, s=4,
                       label=r'$\mathcal{D}_{\mathrm{val}}$',   color='orange', rasterized=True)
            ax.set_xlabel(f'{fmt.upper()} compressed size (bytes)', fontsize=11)
            ax.set_ylabel(ylabel, fontsize=13)
            ax.set_title(f'{fmt.upper()} — {"calibrated" if col == 0 else "raw MSE"}', fontsize=11)
            ax.legend(fontsize=10)

    plt.tight_layout()
    out_path = 'imagenet_mia_complexity_compare.svg'
    plt.savefig(out_path)
    print(f"\nSaved comparison scatter plot to {out_path}")


if __name__ == "__main__":
    main()
