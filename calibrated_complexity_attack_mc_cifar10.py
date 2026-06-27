import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import pearsonr, spearmanr
import io
from PIL import Image
import random
import os

# --- Configuration ---
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member/checkpoint.500000.pt'
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

ATTACK_T = 0.5
BATCH_SIZE = 128
N_SAMPLES = 2000
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IF_REFLOW = False  # Whether to wrap the model in Reflow (True for Reflow checkpoints, False for RF checkpoints)


def seed_everything(seed=42):
    """
    Locks the seed for all random number generators to ensure reproducibility.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU

    # Ensure deterministic behavior in CUDA (might slow down training slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_tpr_at_fpr(y_true, y_scores, target_fpr=0.01):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    return np.interp(target_fpr, fpr, tpr)

# --- Dataset ---
class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

# --- Complexity Measure ---
def get_complexity_scores(images_tensor):
    """
    Approximates image complexity using JPEG file size.
    images_tensor: [B, 3, 32, 32] (Normalized [-1, 1])
    """
    complexities = []
    # Denormalize to [0, 255] for PIL
    imgs_uint8 = ((images_tensor * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()

    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy() # [H, W, C]
        pil_img = Image.fromarray(img_np)

        # Measure JPG size
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        size = len(buffer.getvalue())
        complexities.append(size)

    return torch.tensor(complexities, device=images_tensor.device, dtype=torch.float)

@torch.no_grad()
def compute_calibrated_score(model, dataloader, device, t_val):
    """
    Computes Calibrated Score = MSE(x) / Complexity(x)
    Also returns Raw MSE for comparison.
    """
    model.eval()
    calibrated_scores = []
    raw_mse_scores = []
    complexity_scores = []
    naive_scores = []

    print(f"Running Complexity-Calibrated Attack (t={t_val})...")

    for batch_idx, x in tqdm(enumerate(dataloader), total=len(dataloader)):
        x = x.to(device)
        batch_size = x.shape[0]

        # 1. Compute MSE
        n_mc = 5
        v_pred_total = torch.zeros_like(x, device=device)
        for _ in range(n_mc):
            epsilon = torch.randn_like(x)
            t_batch = torch.ones(batch_size, device=device) * t_val
            t_expanded = t_batch.view(-1, 1, 1, 1)

            x_t = t_expanded * x + (1 - t_expanded) * epsilon
            v_pred = model(x_t, t_batch)
            v_pred_total += v_pred

        v_pred = v_pred_total / n_mc
        mse = (x - v_pred).pow(2).mean(dim=[1, 2, 3])

        # 2. Compute Complexity (JPEG Size)
        complexity = get_complexity_scores(x)


        # Avoid division by zero
        calibrated = mse / complexity

        # 1. Compute MSE
        epsilon = torch.randn_like(x)
        t_batch = torch.ones(batch_size, device=device) * t_val
        t_expanded = t_batch.view(-1, 1, 1, 1)

        x_t = t_expanded * x + (1 - t_expanded) * epsilon
        v_pred = model(x_t, t_batch)
        x_recon = v_pred + epsilon

        naive_mse = (x - x_recon).pow(2).mean(dim=[1, 2, 3])


        calibrated_scores.extend(calibrated.cpu().numpy())
        raw_mse_scores.extend(mse.cpu().numpy())
        complexity_scores.extend(complexity.cpu().numpy())
        naive_scores.extend(naive_mse.cpu().numpy())

    return np.array(calibrated_scores), np.array(raw_mse_scores), np.array(complexity_scores), np.array(naive_scores)


def _render_layer(x, y, color, alpha, s, xlim, ylim, render_size):
    """Render one scatter layer onto a black background for additive blending.
    render_size must match the axes display pixel dimensions so point density
    is identical to a standard plt.scatter at the same alpha/s."""
    w, h = render_size
    dpi = 100
    fig_t = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax_t = fig_t.add_axes([0, 0, 1, 1])
    fig_t.patch.set_facecolor('black')
    ax_t.set_facecolor('black')
    ax_t.scatter(x, y, c=color, alpha=alpha, s=s, linewidths=0)
    ax_t.set_xlim(xlim)
    ax_t.set_ylim(ylim)
    ax_t.axis('off')
    fig_t.canvas.draw()
    cw, ch = fig_t.canvas.get_width_height()
    buf = np.asarray(fig_t.canvas.buffer_rgba(), dtype=np.uint8).copy().reshape(ch, cw, 4)
    plt.close(fig_t)
    return buf[:, :, :3].astype(float) / 255.0


def _blend_to_white(img1, img2):
    """Additively blend two layers (on black bg) onto a white background.
    Non-overlapping areas match standard alpha=0.3 scatter exactly.
    Overlapping areas are progressively desaturated towards a neutral tone
    so the transition looks natural rather than vivid pink."""
    blended = np.clip(img1 + img2, 0, 1)
    white_fill = 1.0 - blended.max(axis=2, keepdims=True)
    result = np.clip(blended + white_fill, 0, 1)

    # overlap_strength is high only where BOTH layers have significant colour
    overlap = np.clip(img1.max(axis=2, keepdims=True) * img2.max(axis=2, keepdims=True) * 4, 0, 1)
    gray = result.mean(axis=2, keepdims=True)
    # In full overlap: keep 35% of hue (65% towards gray) -> muted neutral tone
    desaturated = gray + 0.3 * (result - gray)
    result = result * (1 - overlap) + desaturated * overlap

    return np.clip(result, 0, 1)


def main():
    seed_everything(42)

    # --- Load Model ---
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    base_model = Unet(dim=128, dim_mults=(1, 2, 2, 2), channels=3, flash_attn=True, dropout=0.1)
    rf_model = RectifiedFlow(base_model, data_shape=(3, 32, 32))
    if IF_REFLOW:
        rf_model = Reflow(rf_model)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if 'model' in checkpoint:
        rf_model.load_state_dict(checkpoint['model'], strict=True)
    else:
        rf_model.load_state_dict(checkpoint, strict=True)
    rf_model.to(DEVICE)

    if IF_REFLOW:
        model_vector_field = rf_model.model.model
    else:
        model_vector_field = rf_model.model

    # --- Load Data ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)

    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()
    mia_val_idxs = split["mia_eval_idxs"].tolist()

    train_subset = Subset(full_train, mia_train_idxs)
    val_subset = Subset(full_train, mia_val_idxs)
    train_loader = DataLoader(DropLabelsDataset(train_subset), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(DropLabelsDataset(val_subset), batch_size=BATCH_SIZE, shuffle=False)

    # --- Run Attack ---
    tr_cal, tr_raw, tr_comp, tr_naive = compute_calibrated_score(model_vector_field, train_loader, DEVICE, ATTACK_T)
    val_cal, val_raw, val_comp, val_naive = compute_calibrated_score(model_vector_field, val_loader, DEVICE, ATTACK_T)

    # --- Metrics ---
    # Construct true labels (1: Train/Member, 0: Val/Non-member)
    y_true = np.concatenate([np.ones(len(tr_raw)), np.zeros(len(val_raw))])

    # Construct prediction scores
    # (Note: raw and cal are negated because a lower MSE indicates a training sample)
    scores_raw = -np.concatenate([tr_raw, val_raw])
    scores_comp = np.concatenate([tr_comp, val_comp])
    scores_cal = -np.concatenate([tr_cal, val_cal])
    scores_naive = -np.concatenate([tr_naive, val_naive])

    # Calculate AUC
    auc_raw = roc_auc_score(y_true, scores_raw)
    auc_comp = roc_auc_score(y_true, scores_comp)
    auc_cal = roc_auc_score(y_true, scores_cal)
    auc_naive = roc_auc_score(y_true, scores_naive)

    # Calculate TPR @ 10% FPR
    tpr10_raw = compute_tpr_at_fpr(y_true, scores_raw, target_fpr=0.01)
    tpr10_comp = compute_tpr_at_fpr(y_true, scores_comp, target_fpr=0.01)
    tpr10_cal = compute_tpr_at_fpr(y_true, scores_cal, target_fpr=0.01)
    tpr10_naive = compute_tpr_at_fpr(y_true, scores_naive, target_fpr=0.01)

    # --- Correlation Analysis ---
    p_corr_tr, _ = pearsonr(tr_comp, tr_raw)
    s_corr_tr, _ = spearmanr(tr_comp, tr_raw)

    p_corr_val, _ = pearsonr(val_comp, val_raw)
    s_corr_val, _ = spearmanr(val_comp, val_raw)

    print("\n" + "="*50)
    print(f"MIA Results (t={ATTACK_T})")
    print("="*50)
    print(f"1. Raw MSE          - AUC: {auc_raw:.4f} | TPR@10%FPR: {tpr10_raw:.4f}")
    print(f"2. Complexity Bias  - AUC: {auc_comp:.4f} | TPR@10%FPR: {tpr10_comp:.4f} (Should be near baseline)")
    print(f"3. Calibrated       - AUC: {auc_cal:.4f} | TPR@10%FPR: {tpr10_cal:.4f}")
    print(f"4. Naive MSE        - AUC: {auc_naive:.4f} | TPR@10%FPR: {tpr10_naive:.4f}")
    print("-" * 50)

    if auc_cal > auc_raw:
        print(">> SUCCESS: Calibration improved attack!")
        print(f">> AUC Improvement (naive -> mc): +{auc_raw - auc_naive:.4f}")
        print(f">> AUC Improvement (mc -> calibrated): +{auc_cal - auc_raw:.4f}")
        print(f">> TPR Improvement (naive -> mc): +{tpr10_raw - tpr10_naive:.4f} (at 10% FPR)")
        print(f">> TPR Improvement (mc -> calibrated): +{tpr10_cal - tpr10_raw:.4f} (at 10% FPR)")
    else:
        print(">> Note: Calibration didn't help. Dataset might be homogeneous.")

    print("\n" + "="*50)
    print("Correlation Analysis: Input Complexity vs T_mc (MSE)")
    print("="*50)
    print(f"[Train] Pearson: {p_corr_tr:.4f} | Spearman: {s_corr_tr:.4f}")
    print(f"[Val]   Pearson: {p_corr_val:.4f} | Spearman: {s_corr_val:.4f}")
    print("="*50)

    # --- Plot: MSE vs Complexity ---
    fig, ax = plt.subplots(figsize=(8, 6))

    # Combine data to find global thresholds
    all_raw = np.concatenate([tr_cal, val_cal])
    all_comp = np.concatenate([tr_comp, val_comp])

    # 1. Delete the top 10% data with the largest T_mc (y-axis tail)
    y_threshold = np.percentile(all_raw, 99.99)

    # 2. Delete the extreme 1% largest file sizes to cleanly cut the x-axis tail
    # x_threshold = np.percentile(all_comp, 99)

    # Apply filters
    mask_tr = (tr_cal <= y_threshold)
    mask_val = (val_cal <= y_threshold)

    _x = np.concatenate([tr_comp[mask_tr], val_comp[mask_val]])
    _y = np.concatenate([tr_cal[mask_tr], val_cal[mask_val]])
    _xp = (_x.max() - _x.min()) * 0.04
    _yp = (_y.max() - _y.min()) * 0.04
    _xlim = (_x.min() - _xp, _x.max() + _xp)
    _ylim = (_y.min() - _yp, _y.max() + _yp)

    # Draw the figure once to get the exact axes pixel dimensions, then render
    # at that size so point density exactly matches a standard plt.scatter call.
    ax.set_xlim(_xlim)
    ax.set_ylim(_ylim)
    fig.canvas.draw()
    _bbox = ax.get_window_extent()
    _rw, _rh = round(_bbox.width), round(_bbox.height)

    img1 = _render_layer(tr_comp[mask_tr], tr_cal[mask_tr], 'blue', 0.3, 5, _xlim, _ylim, (_rw, _rh))
    img2 = _render_layer(val_comp[mask_val], val_cal[mask_val], 'orange', 0.3, 5, _xlim, _ylim, (_rw, _rh))
    ax.imshow(_blend_to_white(img1, img2), origin='upper',
              extent=[_xlim[0], _xlim[1], _ylim[0], _ylim[1]], aspect='auto', interpolation='nearest')
    ax.set_xlim(_xlim)
    ax.set_ylim(_ylim)
    ax.legend(handles=[Patch(facecolor='blue',   label=r'$x \in \mathcal{D}_{\mathrm{train}}$'),
                       Patch(facecolor='orange', label=r'$x \in \mathcal{D}_{\mathrm{val}}$')], fontsize=13)

    plt.xlabel('Image Complexity measured by Compressed Bitrate', fontsize=13)
    plt.ylabel(r'$T_{\mathrm{mc\_cal}}(x, t=0.5)$', fontsize=18)
    # plt.grid(True, linestyle='--', alpha=0.5)

    plt.savefig('./images/cifar10_mia_calibration_scatter_corrected.svg')
    print(f"\nSaved scatter plot to ./images/cifar10_mia_calibration_scatter_corrected.svg")
    # print(f"Removed top 10% of T_mc outliers (Threshold: {y_threshold:.4f})")

        # --- Plot: MSE vs Complexity ---
    fig2, ax2 = plt.subplots(figsize=(8, 6))

    # Combine data to find global thresholds
    all_raw = np.concatenate([tr_raw, val_raw])
    all_comp = np.concatenate([tr_comp, val_comp])

    # 1. Delete the top 10% data with the largest T_mc (y-axis tail)
    y_threshold = np.percentile(all_raw, 99.99)

    # 2. Delete the extreme 1% largest file sizes to cleanly cut the x-axis tail
    # x_threshold = np.percentile(all_comp, 99)

    # Apply filters
    mask_tr = (tr_raw <= y_threshold)
    mask_val = (val_raw <= y_threshold)

    _x2 = np.concatenate([tr_comp[mask_tr], val_comp[mask_val]])
    _y2 = np.concatenate([tr_raw[mask_tr], val_raw[mask_val]])
    _xp2 = (_x2.max() - _x2.min()) * 0.04
    _yp2 = (_y2.max() - _y2.min()) * 0.04
    _xlim2 = (_x2.min() - _xp2, _x2.max() + _xp2)
    _ylim2 = (_y2.min() - _yp2, _y2.max() + _yp2)

    ax2.set_xlim(_xlim2)
    ax2.set_ylim(_ylim2)
    fig2.canvas.draw()
    _bbox2 = ax2.get_window_extent()
    _rw2, _rh2 = round(_bbox2.width), round(_bbox2.height)

    img1 = _render_layer(tr_comp[mask_tr], tr_raw[mask_tr], 'blue', 0.3, 5, _xlim2, _ylim2, (_rw2, _rh2))
    img2 = _render_layer(val_comp[mask_val], val_raw[mask_val], 'orange', 0.3, 5, _xlim2, _ylim2, (_rw2, _rh2))
    ax2.imshow(_blend_to_white(img1, img2), origin='upper',
               extent=[_xlim2[0], _xlim2[1], _ylim2[0], _ylim2[1]], aspect='auto', interpolation='nearest')
    ax2.set_xlim(_xlim2)
    ax2.set_ylim(_ylim2)
    ax2.legend(handles=[Patch(facecolor='blue',   label=r'$x \in \mathcal{D}_{\mathrm{train}}$'),
                        Patch(facecolor='orange', label=r'$x \in \mathcal{D}_{\mathrm{val}}$')], fontsize=13)

    plt.xlabel('Image Complexity measured by Compressed Bitrate', fontsize=13)
    plt.ylabel(r'$T_{\mathrm{mc}}(x, t=0.5)$', fontsize=20)
    # plt.grid(True, linestyle='--', alpha=0.5)

    plt.savefig('./images/cifar10_mia_calibration_scatter.svg')
    print(f"\nSaved scatter plot to ./images/cifar10_mia_calibration_scatter.svg")

if __name__ == "__main__":
    main()
