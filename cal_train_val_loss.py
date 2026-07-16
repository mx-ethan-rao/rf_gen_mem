import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import io
import random
import os
import glob

# --- Configuration ---
# Directory containing your checkpoints
CHECKPOINT_DIR = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member'
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'

# Output paths
STATS_DIR = os.path.join(CHECKPOINT_DIR, 'statistics')
os.makedirs(STATS_DIR, exist_ok=True)
SAVE_PATH = os.path.join(STATS_DIR, 'mse_progression_plot.pdf')
CSV_SAVE_PATH = os.path.join(STATS_DIR, 'mse_progression_data.csv')

# Sweep Configuration
T_VAL = 0.5
BATCH_SIZE = 128
MAX_SAMPLES = None  # Set to None to evaluate the entire dataset (will be very slow)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'
IF_REFLOW = False  

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- Dataset Wrapper ---
class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

def get_complexity_scores(images_tensor):
    complexities = []
    imgs_uint8 = ((images_tensor * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()
    
    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy() 
        pil_img = Image.fromarray(img_np)
        
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        size = len(buffer.getvalue())
        complexities.append(size)
        
    return torch.tensor(complexities, device=images_tensor.device, dtype=torch.float)

def get_step(filepath):
    try:
        return int(filepath.split('.')[-2])
    except ValueError:
        return -1

# --- Core Evaluation Logic ---
@torch.no_grad()
def evaluate_loader(model, loader, device, desc="Evaluating"):
    model.eval()
    
    all_orig = []
    all_naive = []
    all_mc = []
    all_cal = []
    
    samples_processed = 0

    for x in tqdm(loader, desc=desc, leave=False):
        x = x.to(device)
        batch_size = x.shape[0]
        
        complexity = get_complexity_scores(x)

        # ---------------------------------------------------------
        # 1. Original RF Loss (Uniform t, NO Monte Carlo)
        # ---------------------------------------------------------
        x_0_orig = torch.randn_like(x)
        t_orig = torch.rand((batch_size,), device=device)
        t_orig_expanded = t_orig.view(-1, 1, 1, 1)
        
        x_t_orig = t_orig_expanded * x + (1 - t_orig_expanded) * x_0_orig
        v_pred_orig = model(x_t_orig, t_orig)
        target_v_orig = x - x_0_orig
        
        orig_loss = (v_pred_orig - target_v_orig).pow(2).mean(dim=[1, 2, 3])
        all_orig.extend(orig_loss.cpu().numpy())

        # ---------------------------------------------------------
        # 2. Recon Metrics (Fixed t=0.5, WITH Monte Carlo)
        # ---------------------------------------------------------
        n_mc = 5
        v_pred_total = torch.zeros_like(x, device=device)
        naive_mse = None

        for i in range(n_mc):
            epsilon = torch.randn_like(x) # x_0 for recon
            t_batch = torch.ones(batch_size, device=device) * T_VAL
            t_expanded = t_batch.view(-1, 1, 1, 1)

            x_t = t_expanded * x + (1 - t_expanded) * epsilon
            v_pred = model(x_t, t_batch)
            v_pred_total += v_pred

            # Capture the first sample to use as the Naive baseline
            if i == 0:
                x_recon = v_pred + epsilon
                naive_mse = (x - x_recon).pow(2).mean(dim=[1, 2, 3])

        # Averages over the Monte Carlo steps
        v_pred_mean = v_pred_total / n_mc 
        
        mc_mse = (x - v_pred_mean).pow(2).mean(dim=[1, 2, 3])
        calibrated_mse = mc_mse / complexity
        
        all_naive.extend(naive_mse.cpu().numpy())
        all_mc.extend(mc_mse.cpu().numpy())
        all_cal.extend(calibrated_mse.cpu().numpy())
        
        samples_processed += batch_size
        if MAX_SAMPLES is not None and samples_processed >= MAX_SAMPLES:
            break

    return np.array(all_orig), np.array(all_naive), np.array(all_mc), np.array(all_cal)

def analyze_and_plot(csv_data):
    df = pd.DataFrame(csv_data)
    df.to_csv(CSV_SAVE_PATH, index=False)
    print(f"Data saved to {CSV_SAVE_PATH}")

    # Plotting using a 2x2 grid to accommodate the 4 metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    steps = df['step'].values

    metrics = [
        ('orig', 'loss value','Original RF Loss (Uniform t) vs. Training Steps', axes[0]),
        ('naive', r'$T_{\mathrm{naive}}(x, t=0.5)$', r'$T_{\mathrm{naive}}$ vs. Training Steps', axes[1]),
        ('mc', r'$T_{\mathrm{mc}}(x, t=0.5)$', r'$T_{\mathrm{mc}}$ vs. Training Steps', axes[2]),
        ('cal', r'$T_{\mathrm{mc\_cal}}(x, t=0.5)$', r'$T_{\mathrm{mc\_cal}}$ vs. Training Steps', axes[3])
    ]

    for prefix, y_label, title, ax in metrics:
        # Train data
        tr_mean = df[f'train_{prefix}_mean'].values
        tr_std = df[f'train_{prefix}_std'].values
        ax.plot(steps, tr_mean, label='Train Mean', color='blue', marker='o', markersize=4)
        ax.fill_between(steps, tr_mean - tr_std, tr_mean + tr_std, color='blue', alpha=0.2)

        # Val data
        val_mean = df[f'val_{prefix}_mean'].values
        val_std = df[f'val_{prefix}_std'].values
        ax.plot(steps, val_mean, label='Val Mean', color='red', marker='s', markersize=4)
        ax.fill_between(steps, val_mean - val_std, val_mean + val_std, color='red', alpha=0.2)

        ax.set_title(title, fontsize=18)
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel(y_label, fontsize=15)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style='plain', axis='x')

    # plt.suptitle('MSE Progression over Training Checkpoints', fontsize=16)
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=300)
    print(f"Plot saved to {SAVE_PATH}")

def main():
    seed_everything(42)
    
    # 1. Initialize Datasets
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),  
    ])
    
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    split = np.load(SPLIT_FILE)
    
    train_subset = DropLabelsDataset(Subset(full_train, split["mia_train_idxs"].tolist()))
    val_subset = DropLabelsDataset(Subset(full_train, split["mia_eval_idxs"].tolist()))
    
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Initialize Base Model Structure
    base_model = Unet(
        dim=128, dim_mults=(1, 2, 2, 2), channels=3, 
        flash_attn=True, dropout=0.1
    )
    rf_model = RectifiedFlow(base_model, data_shape=(3, 32, 32))
    if IF_REFLOW:
        rf_model = Reflow(rf_model)
    rf_model.to(DEVICE)

    # 3. Find and Sort Checkpoints
    ckpt_files = glob.glob(os.path.join(CHECKPOINT_DIR, "*.pt"))
    ckpt_files = [f for f in ckpt_files if get_step(f) != -1]
    ckpt_files.sort(key=get_step)
    
    if not ckpt_files:
        print(f"No checkpoints found in {CHECKPOINT_DIR}")
        return

    csv_data = []

    # 4. Loop Over Checkpoints
    print(f"Starting Evaluation over {len(ckpt_files)} checkpoints...")
    for ckpt_path in tqdm(ckpt_files, desc="Evaluating Checkpoints"):
        step = get_step(ckpt_path)
        # print(f"\nEvaluating Checkpoint: {ckpt_path} (Step {step})")
        
        checkpoint = torch.load(ckpt_path, map_location=DEVICE)
        if 'model' in checkpoint:
            rf_model.load_state_dict(checkpoint['model'], strict=True)
        else:
            rf_model.load_state_dict(checkpoint, strict=True)
        rf_model.to(DEVICE)

        if IF_REFLOW:
            model_vector_field = rf_model.model.model
        else:
            model_vector_field = rf_model.model

        # Evaluate
        tr_orig, tr_naive, tr_mc, tr_cal = evaluate_loader(model_vector_field, train_loader, DEVICE, desc=f"Train (Step {step})")
        val_orig, val_naive, val_mc, val_cal = evaluate_loader(model_vector_field, val_loader, DEVICE, desc=f"Val (Step {step})")

        # Aggregate Statistics
        csv_data.append({
            'step': step,
            
            'train_orig_mean': np.mean(tr_orig), 'train_orig_std': np.std(tr_orig),
            'val_orig_mean': np.mean(val_orig), 'val_orig_std': np.std(val_orig),
            
            'train_naive_mean': np.mean(tr_naive), 'train_naive_std': np.std(tr_naive),
            'val_naive_mean': np.mean(val_naive), 'val_naive_std': np.std(val_naive),
            
            'train_mc_mean': np.mean(tr_mc), 'train_mc_std': np.std(tr_mc),
            'val_mc_mean': np.mean(val_mc), 'val_mc_std': np.std(val_mc),
            
            'train_cal_mean': np.mean(tr_cal), 'train_cal_std': np.std(tr_cal),
            'val_cal_mean': np.mean(val_cal), 'val_cal_std': np.std(val_cal),
        })

    # 5. Save and Plot
    analyze_and_plot(csv_data)

if __name__ == "__main__":
    main()