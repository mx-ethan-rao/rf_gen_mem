import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image, make_grid
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow, ReflowGAN, Discriminator
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import io
from PIL import Image
import random
import os
import glob
import pandas as pd
from torchmetrics.image.fid import FrechetInceptionDistance
import time
from scipy.special import digamma, gammaln  # For KL entropy estimator

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
CHECKPOINT_ROOT = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member_expo_pdf_alpha4'
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

# Evaluation Settings
ATTACK_T = 0.5
FID_SAMPLES = 5000      # Also used as the size of generated set G_n for GS / Entropy
BATCH_SIZE = 64
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IF_REFLOW = False

# Only evaluate these specific steps
TARGET_STEPS = {100000, 200000, 300000, 400000, 500000}

# DINOv2 settings for GS / Entropy (paper uses DINOv2 feature space)
DINO_MODEL_NAME = 'dinov2_vits14'   # 384-dim features; lighter than vitb14
DINO_INPUT_SIZE = 224                # standard ViT input size
DINO_FEAT_DIM = 384                  # ViT-S/14 → 384 features

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

def get_complexity_scores(images_tensor):
    """Complexity via JPG size. Input is [-1, 1]."""
    imgs_uint8 = ((images_tensor * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()
    complexities = []
    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(img_np)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        complexities.append(len(buffer.getvalue()))
    return torch.tensor(complexities, device=images_tensor.device, dtype=torch.float)

# -----------------------------------------------------------------------------
# DINOv2 Feature Extractor (for GS and Entropy)
# -----------------------------------------------------------------------------
class DINOFeatureExtractor:
    """
    Extracts DINOv2 features. The paper computes nearest-neighbor distances
    (used by both Generalization Score and KL entropy estimator) in DINOv2
    feature space: kappa(x, y) = ||h(x) - h(y)||_2.
    """
    def __init__(self, model_name=DINO_MODEL_NAME, device=DEVICE):
        print(f"[Log] Loading DINOv2 model: {model_name}")
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model = self.model.to(device).eval()
        self.device = device
        # ImageNet normalization (DINOv2 expects ImageNet stats)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, images_uint8, batch_size=64):
        """
        Args:
            images_uint8: tensor [N, 3, H, W] in uint8 [0, 255]
        Returns:
            feats: tensor [N, D] on CPU (float32)
        """
        feats_list = []
        N = images_uint8.shape[0]
        for i in range(0, N, batch_size):
            batch = images_uint8[i:i + batch_size].to(self.device).float() / 255.0
            # Resize to DINOv2 input size
            batch = F.interpolate(batch, size=DINO_INPUT_SIZE, mode='bilinear', align_corners=False)
            # Normalize with ImageNet stats
            batch = (batch - self.mean) / self.std
            f = self.model(batch)  # [B, D]
            feats_list.append(f.cpu())
        return torch.cat(feats_list, dim=0)

# -----------------------------------------------------------------------------
# Pairwise Nearest-Neighbor utilities
# -----------------------------------------------------------------------------
@torch.no_grad()
def nn_distances_cross(feats_a, feats_b, device=DEVICE, chunk=512):
    """
    For each row of feats_a, return the distance to its nearest neighbor in feats_b.
    Used for Generalization Score: for each x in G_n, find min_{z in D_n} ||h(x)-h(z)||_2.
    """
    a = feats_a.to(device)
    b = feats_b.to(device)
    # Pre-compute squared norms once
    b_sq = (b * b).sum(dim=1)  # [Nb]
    nn_d = torch.zeros(a.shape[0], device=device)
    for i in range(0, a.shape[0], chunk):
        a_chunk = a[i:i + chunk]                # [c, D]
        a_sq = (a_chunk * a_chunk).sum(dim=1)   # [c]
        # squared euclidean: ||a||^2 + ||b||^2 - 2 a.b
        d2 = a_sq.unsqueeze(1) + b_sq.unsqueeze(0) - 2.0 * a_chunk @ b.T
        d2 = d2.clamp(min=0)
        d = torch.sqrt(d2)
        nn_d[i:i + chunk] = d.min(dim=1).values
    return nn_d.cpu()

@torch.no_grad()
def nn_distances_self(feats, device=DEVICE, chunk=512):
    """
    For each row of feats, return the distance to its nearest neighbor in feats
    (excluding itself). Used for the KL entropy estimator on a single dataset.
    """
    f = feats.to(device)
    N = f.shape[0]
    f_sq = (f * f).sum(dim=1)  # [N]
    nn_d = torch.zeros(N, device=device)
    for i in range(0, N, chunk):
        f_chunk = f[i:i + chunk]                # [c, D]
        f_chunk_sq = (f_chunk * f_chunk).sum(dim=1)
        d2 = f_chunk_sq.unsqueeze(1) + f_sq.unsqueeze(0) - 2.0 * f_chunk @ f.T
        d2 = d2.clamp(min=0)
        # mask out self
        idxs = torch.arange(i, min(i + chunk, N), device=device)
        d2[torch.arange(idxs.shape[0], device=device), idxs] = float('inf')
        d = torch.sqrt(d2)
        nn_d[i:i + chunk] = d.min(dim=1).values
    return nn_d.cpu()

# -----------------------------------------------------------------------------
# Generalization Score (Eq. 1 in the paper)
# -----------------------------------------------------------------------------
def compute_generalization_score(gen_feats, train_feats):
    """
    GS(n) = (1/|G_n|) * sum_{x in G_n} min_{z in D_n} ||h(x) - h(z)||_2

    Higher GS = generated images are farther from training set = more generalization.
    Lower GS  = generated images are close to training images = memorization (collapse).
    """
    nn_d = nn_distances_cross(gen_feats, train_feats)
    return float(nn_d.mean().item())

# -----------------------------------------------------------------------------
# Differential Entropy via KL estimator (Eq. 2 in the paper)
# -----------------------------------------------------------------------------
def kl_entropy_estimator(feats, gamma=1):
    """
    Kozachenko-Leonenko (KL) entropy estimator (Eq. 2):
        H_hat_gamma(D) = psi(|D|) - psi(gamma) + log(c_d) + (d / |D|) * sum_x log(eps_gamma(x))

    where:
        - psi: digamma function
        - c_d = pi^(d/2) / Gamma(d/2 + 1): volume of unit ball in R^d
        - eps_gamma(x): distance to gamma-th nearest neighbor of x
        - d: feature dimensionality

    The paper uses gamma=1 (nearest neighbor).

    Lower entropy => synthetic data more concentrated / spiky => closer to collapse.
    """
    feats = feats.float()
    N, d = feats.shape
    assert gamma == 1, "Paper uses gamma=1 (nearest neighbor); this implementation only supports gamma=1."

    # eps_1(x): distance to 1st nearest neighbor (excluding x itself)
    nn_d = nn_distances_self(feats)
    # Avoid log(0) for any duplicate features
    nn_d = nn_d.clamp(min=1e-12)

    # log(c_d) = (d/2) * log(pi) - log(Gamma(d/2 + 1))
    log_c_d = (d / 2.0) * np.log(np.pi) - gammaln(d / 2.0 + 1.0)

    H = (
        digamma(N)
        - digamma(gamma)
        + log_c_d
        + (d / N) * float(torch.log(nn_d).sum().item())
    )
    return float(H)

# -----------------------------------------------------------------------------
# MIA AUC (Calibrated)
# -----------------------------------------------------------------------------
@torch.no_grad()
def calculate_mia_auc(model, train_loader, val_loader, device, t_val):
    model.eval()
    t0 = time.time()

    def get_scores(loader):
        mse_scores = []
        comp_scores = []
        for x in loader:
            x = x.to(device)
            B = x.shape[0]
            n_mc = 5
            v_pred_total = torch.zeros_like(x, device=device)
            for _ in range(n_mc):
                t_batch = torch.ones(B, device=device) * t_val
                epsilon = torch.randn_like(x)
                t_expand = t_batch.view(-1, 1, 1, 1)
                x_t = t_expand * x + (1 - t_expand) * epsilon
                v_pred = model(x_t, t_batch)
                v_pred_total += v_pred
            v_pred = v_pred_total / n_mc
            mse = (x - v_pred).pow(2).mean(dim=[1, 2, 3])
            comp = get_complexity_scores(x)
            mse_scores.extend(mse.cpu().numpy())
            comp_scores.extend(comp.cpu().numpy())
        return np.array(mse_scores), np.array(comp_scores)

    print("   [Log] Running MIA on Train Set...")
    t_train_start = time.time()
    tr_mse, tr_comp = get_scores(train_loader)
    print(f"   [Log] Train Set MIA finished in {time.time() - t_train_start:.2f}s")

    print("   [Log] Running MIA on Val Set...")
    t_val_start = time.time()
    val_mse, val_comp = get_scores(val_loader)
    print(f"   [Log] Val Set MIA finished in {time.time() - t_val_start:.2f}s")

    tr_cal = tr_mse / tr_comp
    val_cal = val_mse / val_comp

    y_true = np.concatenate([np.ones(len(tr_cal)), np.zeros(len(val_cal))])
    y_scores = -np.concatenate([tr_cal, val_cal])
    auc = roc_auc_score(y_true, y_scores)
    print(f"   [Log] Total MIA Calculation Time: {time.time() - t0:.2f}s")
    return auc

# -----------------------------------------------------------------------------
# Main Evaluation Pipeline
# -----------------------------------------------------------------------------
def main():
    seed_everything(42)
    start_total_time = time.time()

    # 1. Setup Directories
    parent_dir = CHECKPOINT_ROOT
    stats_dir = os.path.join(parent_dir, 'statistics')
    img_dir = os.path.join(stats_dir, 'images')
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    csv_path = os.path.join(stats_dir, 'metrics_mc.csv')
    plot_path = os.path.join(stats_dir, 'metrics_mc_plot.png')
    plot_collapse_path = os.path.join(stats_dir, 'metrics_collapse_plot.png')

    print(f"--- Starting Evaluation ---")
    print(f"Checkpoints: {CHECKPOINT_ROOT}")
    print(f"Output:      {stats_dir}")
    print(f"Target steps: {sorted(TARGET_STEPS)}")

    # 2. Load Data
    print("[Log] Loading Datasets...")
    t_data_load = time.time()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),  # [-1, 1]
    ])
    full_dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)

    split = np.load(SPLIT_FILE)
    train_idxs = split["mia_train_idxs"].tolist()
    val_idxs = split["mia_eval_idxs"].tolist()

    ds_train = Subset(full_dataset, train_idxs)
    ds_val = Subset(full_dataset, val_idxs)

    loader_mia_train = DataLoader(DropLabelsDataset(Subset(full_dataset, train_idxs)),
                                  batch_size=BATCH_SIZE, shuffle=False)
    loader_mia_val = DataLoader(DropLabelsDataset(Subset(full_dataset, val_idxs)),
                                batch_size=BATCH_SIZE, shuffle=False)
    print(f"[Log] Dataset/Loaders init took {time.time() - t_data_load:.2f}s")

    def get_real_images_uint8(dataset, num_samples):
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        gathered = []
        for x, _ in loader:
            x_uint8 = ((x * 0.5 + 0.5) * 255).clamp(0, 255).to(dtype=torch.uint8)
            gathered.append(x_uint8)
            if sum(len(b) for b in gathered) >= num_samples:
                break
        return torch.cat(gathered)[:num_samples]

    print("[Log] Pre-loading real data for FID (converting to uint8)...")
    t_fid_preload = time.time()
    real_train_uint8 = get_real_images_uint8(ds_train, FID_SAMPLES)
    real_val_uint8 = get_real_images_uint8(ds_val, FID_SAMPLES)
    real_full_uint8 = get_real_images_uint8(full_dataset, FID_SAMPLES)
    print(f"[Log] FID Real Data Pre-load took {time.time() - t_fid_preload:.2f}s")

    # 3. Load DINOv2 once and pre-compute features for the training set
    # (D_n in the paper = the dataset the diffusion model was trained on, i.e. ds_train)
    dino = DINOFeatureExtractor()
    print("[Log] Pre-computing DINOv2 features for training set (used as D_n for GS)...")
    t_dino_train = time.time()
    train_feats = dino.extract(real_train_uint8, batch_size=BATCH_SIZE)
    print(f"[Log] Train feats shape: {tuple(train_feats.shape)} | "
          f"took {time.time() - t_dino_train:.2f}s")

    # 4. Initialize Diffusion Model Structure
    print("[Log] Initializing Model...")
    base_model = Unet(
        dim=128, dim_mults=(1, 2, 2, 2), channels=3,
        flash_attn=True, dropout=0.1
    )
    rf_model = RectifiedFlow(base_model, data_shape=(3, 32, 32))
    if IF_REFLOW:
        rf_model = Reflow(rf_model)
    rf_model.to(DEVICE)

    # 5. Find Checkpoints, filter to target steps
    ckpt_files = glob.glob(os.path.join(CHECKPOINT_ROOT, "*.pt"))

    def get_step(p):
        try:
            return int(p.split('.')[-2])
        except Exception:
            return 0

    # Build mapping {step: path} and filter to TARGET_STEPS
    step_to_path = {}
    for ckpt in ckpt_files:
        s = get_step(ckpt)
        if s in TARGET_STEPS:
            step_to_path[s] = ckpt

    missing = TARGET_STEPS - set(step_to_path.keys())
    if missing:
        print(f"[Warn] Missing checkpoints for steps: {sorted(missing)}")

    selected_paths = [step_to_path[s] for s in sorted(step_to_path.keys())]
    for ckpt in selected_paths:
        print(f"[Log] Will evaluate: step={get_step(ckpt)} | path={ckpt}")

    results = []

    # 6. Iterate Selected Checkpoints
    print(f"[Log] Selected {len(selected_paths)} checkpoints. Starting Loop.")
    for ckpt_path in tqdm(selected_paths, desc="Evaluating Checkpoints"):
        step_start_time = time.time()
        step = get_step(ckpt_path)
        print(f"\n[Log] Processing Checkpoint Step: {step}")

        # ---- Load Weights ----
        t_load_weights = time.time()
        pkg = torch.load(ckpt_path, map_location=DEVICE)
        if 'ema_model' in pkg and pkg['ema_model']:
            ema_dict = {k.replace('ema_model.', ''): v for k, v in pkg['ema_model'].items() if k.startswith('ema_model.')}
            rf_model.load_state_dict(ema_dict, strict=True)
            print(f"   [Log] EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        elif 'ema' in pkg and pkg['ema']:
            ema_dict = {k.replace('ema_model.', ''): v for k, v in pkg['ema'].items() if k.startswith('ema_model.')}
            rf_model.load_state_dict(ema_dict, strict=True)
            print(f"   [Log] EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        elif 'model' in pkg:
            rf_model.load_state_dict(pkg['model'], strict=True)
            print(f"   [Log] Model w/o EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        else:
            rf_model.load_state_dict(pkg, strict=True)

        if IF_REFLOW:
            vector_field = rf_model.model.model
        else:
            vector_field = rf_model.model

        # ---- A. Generate Samples ----
        print(f"   [Log] Generating {FID_SAMPLES} samples...")
        t_sample_start = time.time()
        rf_model.eval()
        z0 = torch.randn(FID_SAMPLES, 3, 32, 32, device=DEVICE)

        generated_batches = []
        gen_loader = DataLoader(z0, batch_size=BATCH_SIZE)

        for z_batch in gen_loader:
            with torch.no_grad():
                imgs_batch = rf_model.sample(noise=z_batch, steps=50, data_shape=(3, 32, 32))
                imgs_uint8 = (imgs_batch * 255).clamp(0, 255).to(dtype=torch.uint8)
                generated_batches.append(imgs_uint8.cpu())

        fake_images_uint8 = torch.cat(generated_batches)
        print(f"   [Log] Sampling finished in {time.time() - t_sample_start:.2f}s")

        # Save grid of first 16 images
        grid_img = make_grid(fake_images_uint8[:16].float() / 255.0, nrow=4, normalize=False)
        save_image(grid_img, os.path.join(img_dir, f'step_{step}.png'))

        # ---- B. FIDs ----
        print("   [Log] Calculating FID Scores...")
        t_fid_calc = time.time()
        fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(DEVICE)

        def compute_fid(real_uint8, fake_uint8):
            fid_metric.reset()
            for i in range(0, len(real_uint8), BATCH_SIZE):
                fid_metric.update(real_uint8[i:i + BATCH_SIZE].to(DEVICE), real=True)
            for i in range(0, len(fake_uint8), BATCH_SIZE):
                fid_metric.update(fake_uint8[i:i + BATCH_SIZE].to(DEVICE), real=False)
            return fid_metric.compute().item()

        fid_train = compute_fid(real_train_uint8, fake_images_uint8)
        fid_val = compute_fid(real_val_uint8, fake_images_uint8)
        fid_full = compute_fid(real_full_uint8, fake_images_uint8)
        print(f"   [Log] FID Calculation finished in {time.time() - t_fid_calc:.2f}s")

        # ---- C. Generalization Score & Entropy (DINOv2 feature space) ----
        print("   [Log] Computing DINOv2 features for generated images...")
        t_dino = time.time()
        gen_feats = dino.extract(fake_images_uint8, batch_size=BATCH_SIZE)
        print(f"   [Log] Gen feats shape: {tuple(gen_feats.shape)} | "
              f"took {time.time() - t_dino:.2f}s")

        print("   [Log] Computing Generalization Score (Eq. 1)...")
        t_gs = time.time()
        gs = compute_generalization_score(gen_feats, train_feats)
        print(f"   [Log] GS = {gs:.4f} | took {time.time() - t_gs:.2f}s")

        print("   [Log] Computing Differential Entropy via KL estimator (Eq. 2)...")
        t_ent = time.time()
        # Entropy of the GENERATED set G_n: this is what shrinks under collapse
        entropy_gen = kl_entropy_estimator(gen_feats, gamma=1)
        # Entropy of the TRAIN set as a baseline reference (constant across steps,
        # but useful for a sanity check / ratio)
        entropy_train = kl_entropy_estimator(train_feats, gamma=1)
        print(f"   [Log] Entropy(G_n) = {entropy_gen:.4f} | "
              f"Entropy(D_train) = {entropy_train:.4f} | "
              f"took {time.time() - t_ent:.2f}s")

        # ---- D. MIA Attack ----
        print("   [Log] Calculating MIA AUC...")
        auc_score = calculate_mia_auc(vector_field, loader_mia_train, loader_mia_val, DEVICE, ATTACK_T)

        print(f"Step {step}: "
              f"FID(train)={fid_train:.2f} | FID(val)={fid_val:.2f} | FID(full)={fid_full:.2f} | "
              f"GS={gs:.4f} | H(G_n)={entropy_gen:.4f} | AUC={auc_score:.4f}")
        print(f"   [Log] Total time for Checkpoint {step}: {time.time() - step_start_time:.2f}s")

        results.append({
            'step': step,
            'fid_train': fid_train,
            'fid_val': fid_val,
            'fid_full': fid_full,
            'gs': gs,
            'entropy_gen': entropy_gen,
            'entropy_train': entropy_train,
            'auc': auc_score,
        })

        # Save CSV incrementally
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)

    if len(results) == 0:
        print("[Error] No checkpoints evaluated. Exiting.")
        return

    # 7. Plots
    print("[Log] Generating Final Plots...")
    df = pd.read_csv(csv_path).sort_values('step')

    # ----- Plot A: original FID + AUC dual-axis -----
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Step')
    ax1.set_ylabel('FID Score (Lower is Better)', color='tab:blue')
    l1, = ax1.plot(df['step'], df['fid_train'], label='FID (Train)', color='tab:blue', linestyle='--', alpha=0.6, marker='o')
    l2, = ax1.plot(df['step'], df['fid_val'], label='FID (Val)', color='tab:cyan', linestyle='--', alpha=0.6, marker='o')
    l3, = ax1.plot(df['step'], df['fid_full'], label='FID (Full)', color='navy', linewidth=2, marker='o')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel('MIA AUC (0.50 is Random)', color='tab:red')
    l4, = ax2.plot(df['step'], df['auc'], label='Attack AUC', color='tab:red', marker='o', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:red')

    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines],
               loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=4)
    plt.title('Training Dynamics: Generation Quality vs Privacy Leakage')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved plot to {plot_path}")

    # ----- Plot B: Collapse diagnostics (GS + Entropy + FID full) -----
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Generalization Score (Higher = More Generalization)', color='tab:green')
    p1, = ax1.plot(df['step'], df['gs'], label='Generalization Score',
                   color='tab:green', marker='o', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='tab:green')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Differential Entropy of Generated Set (Higher = More Diverse)',
                   color='tab:purple')
    p2, = ax2.plot(df['step'], df['entropy_gen'], label='Entropy H(G_n)',
                   color='tab:purple', marker='s', linewidth=2)
    # Plot reference entropy of training set (horizontal-ish line)
    p3, = ax2.plot(df['step'], df['entropy_train'], label='Entropy H(D_train) [ref]',
                   color='tab:purple', linestyle=':', alpha=0.6)
    ax2.tick_params(axis='y', labelcolor='tab:purple')

    plt.title('Model Collapse Diagnostics: Generalization Score & Entropy '
              '(per Shi et al., NeurIPS 2025)')
    lines = [p1, p2, p3]
    ax1.legend(lines, [l.get_label() for l in lines],
               loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    plt.tight_layout()
    plt.savefig(plot_collapse_path, dpi=150)
    plt.close()
    print(f"Saved collapse-diagnostics plot to {plot_collapse_path}")

    print(f"Evaluation Complete. Total Runtime: {time.time() - start_total_time:.2f}s")


if __name__ == "__main__":
    main()