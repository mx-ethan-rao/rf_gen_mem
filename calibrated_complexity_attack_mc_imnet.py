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
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/IMNT64_centered/checkpoints/rf_stage1/checkpoint.100000.pt'
DATA_ROOT = '/cranberry/ethanrao/RF/IMNT64/data1'


ATTACK_T = 0.30
BATCH_SIZE = 128
N_SAMPLES = 2000
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IF_REFLOW = False  # Whether to wrap the model in Reflow (True for Reflow checkpoints, False for RF checkpoints)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(DEVICE)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(DEVICE)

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
    imgs_uint8 = ((images_tensor * STD + MEAN) * 255).clamp(0, 255).byte().cpu()
    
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

def main():
    seed_everything(42)
    
    # --- Load Model ---
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    model = Unet(
        dim = 192,                          # Increased base channels for ImageNet capacity
        dim_mults = (1, 2, 3, 4),           # Standard downsampling for 64x64 (64->32->16->8)
        num_residual_streams = 3,           # Increased from default 2 to add network depth
        channels = 3,
        flash_attn = True,                  # Keep this True! Crucial for memory savings at 64x64
        dropout = 0.1,                      # Standard regularization for ImageNet
        attn_dim_head = 64,                 # Beef up the attention capacity (standard in larger models)
        attn_heads = 4,                     # 4 heads * 64 dim = 256 total attention channels
        
        # Optional but recommended if your class supports it:
        full_attn = (False, False, True, True), # Applies attention to 16x16 and 8x8 resolutions
    )
    rf_model = RectifiedFlow(model)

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
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  
    ])

    train_loader = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "train"), transform=transform)
    val_loader = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "val"), transform=transform)

    train_loader = DataLoader(DropLabelsDataset(train_loader), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(DropLabelsDataset(val_loader), batch_size=BATCH_SIZE, shuffle=False)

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
    plt.figure(figsize=(8, 6))
    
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

    plt.scatter(tr_comp[mask_tr], tr_cal[mask_tr], alpha=0.3, s=5, label=r'$x \in \mathcal{D}_{\mathrm{train}}$', color='blue', rasterized=True)
    plt.scatter(val_comp[mask_val], val_cal[mask_val], alpha=0.3, s=5, label=r'$x \in \mathcal{D}_{\mathrm{val}}$', color='orange', rasterized=True)
    
    plt.xlabel('Image Complexity measured by Compressed Bitrate', fontsize=13)
    plt.ylabel(r'$T_{\mathrm{mc\_cal}}(x, t=0.5)$', fontsize=18)
    plt.legend(fontsize=13)
    # plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig('imagenet_mia_calibration_scatter_corrected.svg')
    print(f"\nSaved scatter plot to mia_calibration_scatter.pdf")
    # print(f"Removed top 10% of T_mc outliers (Threshold: {y_threshold:.4f})")

        # --- Plot: MSE vs Complexity ---
    plt.figure(figsize=(8, 6))
    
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

    plt.scatter(tr_comp[mask_tr], tr_raw[mask_tr], alpha=0.3, s=5, label=r'$x \in \mathcal{D}_{\mathrm{train}}$', color='blue', rasterized=True)
    plt.scatter(val_comp[mask_val], val_raw[mask_val], alpha=0.3, s=5, label=r'$x \in \mathcal{D}_{\mathrm{val}}$', color='orange', rasterized=True)
    
    plt.xlabel('Image Complexity measured by Compressed Bitrate', fontsize=13)
    plt.ylabel(r'$T_{\mathrm{mc}}(x, t=0.5)$', fontsize=20)
    plt.legend(fontsize=13)
    # plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig('imagenet_mia_calibration_scatter.svg')
    print(f"\nSaved scatter plot to mia_calibration_scatter.svg")

if __name__ == "__main__":
    main()