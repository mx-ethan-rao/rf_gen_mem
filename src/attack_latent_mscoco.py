"""
MC-averaged MIA attack on Latent Rectified Flow (MS-COCO)

Attack score = MC-averaged MSE between the latent z and the predicted velocity
in latent space, at a fixed noise level t.  No complexity calibration.

Members  (train split): lower MSE → higher membership score
Non-members (test split): higher MSE → lower membership score
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import random
import os
from datasets import load_from_disk
from diffusers import AutoencoderKL

from rectified_flow_pytorch import RectifiedFlow, Unet

# ── Configuration ─────────────────────────────────────────────────────────────
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/MSCOCO/checkpoints/latent_rf_mscoco/checkpoint.45000.pt'
DATA_ROOT       = '/cranberry/ethanrao/cvpr_2026/MSCOCO/coco2017_val_splits'
VAE_REPO        = 'stabilityai/sd-vae-ft-mse'
VAE_SCALE       = 0.18215

IMG_SIZE        = 512
LATENT_H        = IMG_SIZE // 8   # 64
LATENT_W        = IMG_SIZE // 8   # 64
LATENT_C        = 4

ATTACK_T        = 0.45
N_MC            = 5
BATCH_SIZE      = 32
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Transforms (no random flip for evaluation) ────────────────────────────────
_eval_tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])


def preprocess_eval(examples):
    examples['pixel_values'] = [_eval_tf(img.convert('RGB')) for img in examples['image']]
    return examples


class HFImageOnlyDataset(Dataset):
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]['pixel_values']


# ── Reproducibility ───────────────────────────────────────────────────────────
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_tpr_at_fpr(y_true, y_scores, target_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    return float(np.interp(target_fpr, fpr, tpr))


# ── Attack ────────────────────────────────────────────────────────────────────
@torch.no_grad()
def compute_mc_scores(vae, model_vector_field, dataloader, device, t_val, n_mc=5):
    """
    For each image x:
      1. Encode to latent z = VAE_encode(x) * SCALE
      2. MC-average the predicted velocity over n_mc noise samples:
           v_avg = mean_k [ model(t*z + (1-t)*eps_k, t) ]
      3. MC score  = ||z - v_avg||^2   (lower → member)
      4. Naive score = ||z - (v_single + eps_single)||^2  (single-shot, for comparison)

    Returns: mc_mse (np), naive_mse (np)
    """
    model_vector_field.eval()
    mc_scores    = []
    naive_scores = []

    print(f"Running latent MC attack  t={t_val}  n_mc={n_mc} ...")

    for images in tqdm(dataloader):
        images = images.to(device)          # (B, 3, 512, 512)
        B = images.shape[0]

        # Deterministic latent encoding
        z = vae.encode(images).latent_dist.mean * VAE_SCALE  # (B, 4, 64, 64)

        t_batch    = torch.full((B,), t_val, device=device)
        t_expanded = t_batch.view(B, 1, 1, 1)

        # ── MC-averaged velocity ──────────────────────────────────────────────
        v_sum = torch.zeros_like(z)
        for _ in range(n_mc):
            eps  = torch.randn_like(z)
            z_t  = t_expanded * z + (1.0 - t_expanded) * eps
            v    = model_vector_field(z_t, times=t_batch)
            v_sum = v_sum + v

        v_avg  = v_sum / n_mc
        # Perfect model: v_avg → z  →  ||z - v_avg|| → 0
        mc_mse = (z - v_avg).pow(2).mean(dim=[1, 2, 3])

        # ── Single-shot (naive) velocity ──────────────────────────────────────
        eps_naive  = torch.randn_like(z)
        z_t_naive  = t_expanded * z + (1.0 - t_expanded) * eps_naive
        v_naive    = model_vector_field(z_t_naive, times=t_batch)
        # v_naive ≈ z - eps_naive  →  v_naive + eps_naive ≈ z
        z_recon    = v_naive + eps_naive
        naive_mse  = (z - z_recon).pow(2).mean(dim=[1, 2, 3])

        mc_scores.extend(mc_mse.cpu().numpy())
        naive_scores.extend(naive_mse.cpu().numpy())

    return np.array(mc_scores), np.array(naive_scores)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    seed_everything(42)

    # ── Load frozen VAE ───────────────────────────────────────────────────────
    print(f"Loading VAE from {VAE_REPO}...")
    vae = AutoencoderKL.from_pretrained(VAE_REPO)
    vae.eval().requires_grad_(False)
    vae = vae.to(DEVICE)

    # ── Load latent RF model ──────────────────────────────────────────────────
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    unet = Unet(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        channels=LATENT_C,
        flash_attn=True,
        dropout=0.1,
    )
    rf_model = RectifiedFlow(
        unet,
        data_normalize_fn=None,
        data_unnormalize_fn=None,
        time_distribution='exponential',
        time_distribution_params={'alpha': 4.0},
    )

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    rf_model.load_state_dict(state_dict, strict=True)
    rf_model.to(DEVICE)

    # Attack directly on the underlying Unet (vector field)
    model_vector_field = rf_model.model

    # ── Load data ─────────────────────────────────────────────────────────────
    ds       = load_from_disk(DATA_ROOT)
    train_hf = ds['train'].with_transform(preprocess_eval)
    test_hf  = ds['test'].with_transform(preprocess_eval)

    train_dataset = HFImageOnlyDataset(train_hf)
    val_dataset   = HFImageOnlyDataset(test_hf)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)

    print(f"Members (train): {len(train_dataset)} | Non-members (val): {len(val_dataset)}")

    # ── Run attack ────────────────────────────────────────────────────────────
    tr_mc, tr_naive  = compute_mc_scores(vae, model_vector_field, train_loader, DEVICE, ATTACK_T, N_MC)
    val_mc, val_naive = compute_mc_scores(vae, model_vector_field, val_loader,  DEVICE, ATTACK_T, N_MC)

    # ── Metrics ───────────────────────────────────────────────────────────────
    # 1 = member, 0 = non-member
    y_true = np.concatenate([np.ones(len(tr_mc)), np.zeros(len(val_mc))])

    # Lower MSE → more likely member → negate for AUC (higher score = member)
    scores_mc    = -np.concatenate([tr_mc,    val_mc])
    scores_naive = -np.concatenate([tr_naive, val_naive])

    auc_mc    = roc_auc_score(y_true, scores_mc)
    auc_naive = roc_auc_score(y_true, scores_naive)

    tpr1_mc    = compute_tpr_at_fpr(y_true, scores_mc,    target_fpr=0.01)
    tpr1_naive = compute_tpr_at_fpr(y_true, scores_naive, target_fpr=0.01)

    tpr10_mc    = compute_tpr_at_fpr(y_true, scores_mc,    target_fpr=0.10)
    tpr10_naive = compute_tpr_at_fpr(y_true, scores_naive, target_fpr=0.10)

    print('\n' + '=' * 55)
    print(f'Latent RF MIA Results  (t={ATTACK_T}, n_mc={N_MC})')
    print('=' * 55)
    print(f'MC-avg MSE   AUC: {auc_mc:.4f} | TPR@1%FPR: {tpr1_mc:.4f} | TPR@10%FPR: {tpr10_mc:.4f}')
    print(f'Naive MSE    AUC: {auc_naive:.4f} | TPR@1%FPR: {tpr1_naive:.4f} | TPR@10%FPR: {tpr10_naive:.4f}')
    print('-' * 55)
    print(f'MC improvement over naive  ΔAUC: {auc_mc - auc_naive:+.4f}')
    print('=' * 55)

    # ── ROC curve ─────────────────────────────────────────────────────────────
    fpr_mc,    tpr_mc,    _ = roc_curve(y_true, scores_mc)
    fpr_naive, tpr_naive, _ = roc_curve(y_true, scores_naive)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_mc,    tpr_mc,    label=f'MC-avg  (AUC={auc_mc:.4f})',    linewidth=2)
    plt.plot(fpr_naive, tpr_naive, label=f'Naive   (AUC={auc_naive:.4f})', linewidth=1.5, linestyle='--')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=13)
    plt.ylabel('True Positive Rate', fontsize=13)
    plt.title(f'Latent RF MIA – MSCOCO  (t={ATTACK_T})', fontsize=13)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig('latent_rf_mscoco_roc.svg')
    print('Saved ROC curve → latent_rf_mscoco_roc.svg')

    # ── Score histogram ───────────────────────────────────────────────────────
    plt.figure(figsize=(8, 5))
    bins = 80
    plt.hist(-tr_mc,  bins=bins, alpha=0.55, label='Members (train)',     density=True, color='steelblue')
    plt.hist(-val_mc, bins=bins, alpha=0.55, label='Non-members (val)',   density=True, color='tomato')
    plt.xlabel('Latent MC-MSE  (lower = more member-like)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(f'Score distribution  t={ATTACK_T}', fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('latent_rf_mscoco_score_hist.svg')
    print('Saved histogram → latent_rf_mscoco_score_hist.svg')


if __name__ == '__main__':
    main()
