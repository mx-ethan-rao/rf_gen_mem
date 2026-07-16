import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset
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
import time  # Added for logging

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Path to the folder containing your checkpoints (e.g., .../results/rf_stage1)
CHECKPOINT_ROOT = '/cranberry/ethanrao/RF/IMNT64_centered/checkpoints/rf_stage1_exp_alpha4'
DATA_ROOT = '/cranberry/ethanrao/RF/IMNT64/data1'



# Evaluation Settings
ATTACK_T = 0.3
FID_SAMPLES = 2000      # Number of samples to generate for FID (Higher = more accurate, slower)
# MIA_SAMPLES = 1000      # Number of Train/Val samples to use for MIA Attack
BATCH_SIZE = 64
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IF_REFLOW = False       # Set to True if evaluating Reflow models

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(DEVICE)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(DEVICE)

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
    # Convert [-1, 1] -> [0, 255]
    imgs_uint8 = ((images_tensor * STD + MEAN) * 255).clamp(0, 255).byte().cpu()
    complexities = []
    
    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(img_np)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        complexities.append(len(buffer.getvalue()))
        
    return torch.tensor(complexities, device=images_tensor.device, dtype=torch.float)

# -----------------------------------------------------------------------------
# Attack Logic (Complexity Calibrated)
# -----------------------------------------------------------------------------
@torch.no_grad()
def calculate_mia_auc(model, train_loader, val_loader, device, t_val):
    model.eval()
    t0 = time.time() # Log start
    
    def get_scores(loader):
        mse_scores = []
        comp_scores = []
        for x in loader:
            x = x.to(device)
            B = x.shape[0]
            
            n_mc = 5
            v_pred_total = torch.zeros_like(x, device=device)
            for _ in range(n_mc):
                # 1. Reconstruction MSE
                t_batch = torch.ones(B, device=device) * t_val
                epsilon = torch.randn_like(x)
                
                # Interpolate
                t_expand = t_batch.view(-1, 1, 1, 1)
                x_t = t_expand * x + (1 - t_expand) * epsilon
                
                # Predict & Reconstruct
                v_pred = model(x_t, t_batch)
                v_pred_total += v_pred
                # x_recon = v_pred + epsilon
            v_pred = v_pred_total / n_mc    
            mse = (x - v_pred).pow(2).mean(dim=[1, 2, 3])
            
            # 2. Complexity
            comp = get_complexity_scores(x)
            
            mse_scores.extend(mse.cpu().numpy())
            comp_scores.extend(comp.cpu().numpy())
            
        return np.array(mse_scores), np.array(comp_scores)

    # Get Scores
    print("   [Log] Running MIA on Train Set...")
    t_train_start = time.time()
    tr_mse, tr_comp = get_scores(train_loader)
    print(f"   [Log] Train Set MIA finished in {time.time() - t_train_start:.2f}s")
    
    print("   [Log] Running MIA on Val Set...")
    t_val_start = time.time()
    val_mse, val_comp = get_scores(val_loader)
    print(f"   [Log] Val Set MIA finished in {time.time() - t_val_start:.2f}s")
    
    # Calibrated Score: MSE / Complexity
    tr_cal = tr_mse / tr_comp
    val_cal = val_mse / val_comp
    
    # AUC Calculation (Lower Score = Member)
    # We negate scores so that Higher = Member for standard ROC calculation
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
    # parent_dir = os.path.dirname(CHECKPOINT_ROOT)
    parent_dir = CHECKPOINT_ROOT
    stats_dir = os.path.join(parent_dir, 'statistics')
    img_dir = os.path.join(stats_dir, 'images')
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    
    csv_path = os.path.join(stats_dir, 'metrics_mc.csv')
    plot_path = os.path.join(stats_dir, 'metrics_mc_plot.png')

    print(f"--- Starting Evaluation ---")
    print(f"Checkpoints: {CHECKPOINT_ROOT}")
    print(f"Output:      {stats_dir}")

    # 2. Load Data (Real Distribution for FID)
    print("[Log] Loading Datasets...")
    t_data_load = time.time()
    transform = transforms.Compose([
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),

    ])
    ds_train = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "train"), transform=transform)
    ds_val = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "val"), transform=transform)
    
    
    full_dataset = ConcatDataset([ds_train, ds_val])
    loader_mia_train = DataLoader(DropLabelsDataset(ds_train), batch_size=BATCH_SIZE, shuffle=False)
    loader_mia_val = DataLoader(DropLabelsDataset(ds_val), batch_size=BATCH_SIZE, shuffle=False)
    print(f"[Log] Dataset/Loaders init took {time.time() - t_data_load:.2f}s")

    # Loaders for FID Reference (Need uint8 [0, 255] for TorchMetrics)
    # Helper to convert a few batches to uint8 tensor
    def get_real_images_uint8(dataset, num_samples):
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        gathered = []
        for x, _ in loader:
            # [-1, 1] -> [0, 255] uint8
            x_uint8 = ((x.to(DEVICE) * STD + MEAN) * 255).clamp(0, 255).to(dtype=torch.uint8)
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

    # 3. Initialize Model Structure
    print("[Log] Initializing Model...")
    base_model = Unet(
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
    rf_model = RectifiedFlow(base_model, data_shape=(3,64, 64), data_normalize_fn=None, data_unnormalize_fn=None)
    if IF_REFLOW:
        rf_model = Reflow(rf_model)
        # rf_model = ReflowGAN(rectified_flow=rf_model, discriminator=Discriminator(channels=rf_model.data_shape[0]))
    rf_model.to(DEVICE)

    # 4. Find Checkpoints
    ckpt_files = glob.glob(os.path.join(CHECKPOINT_ROOT, "*.pt"))
    # Sort by step number
    def get_step(p):
        try: return int(p.split('.')[-2])
        # try: return int(p.split('_')[-1].split('.')[-2])
        except: return 0
    for ckpt in ckpt_files:
        print(f"Found step: {get_step(ckpt)}")
    ckpt_files.sort(key=get_step)
    
    results = []

    # 5. Iterate Checkpoints
    print(f"[Log] Found {len(ckpt_files)} checkpoints. Starting Loop.")
    for ckpt_path in tqdm(ckpt_files, desc="Evaluating Checkpoints"):
        step_start_time = time.time()
        step = get_step(ckpt_path)
        print(f"\n[Log] Processing Checkpoint Step: {step}")
        
        # Load Weights
        t_load_weights = time.time()
        pkg = torch.load(ckpt_path, map_location=DEVICE)
        # Handle EMA if present
        if 'ema_model' in pkg and pkg['ema_model']:
            # Extract EMA weights
            ema_dict = {k.replace('ema_model.', ''): v for k, v in pkg['ema_model'].items() if k.startswith('ema_model.')}
            rf_model.load_state_dict(ema_dict, strict=True)
            print(f"   [Log] EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        elif 'ema' in pkg and pkg['ema']:
            # If 'ema' is present but not 'ema_model', try loading it directly
            ema_dict = {k.replace('ema_model.', ''): v for k, v in pkg['ema'].items() if k.startswith('ema_model.')}
            rf_model.load_state_dict(ema_dict, strict=True)
            print(f"   [Log] EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        elif 'model' in pkg:
            rf_model.load_state_dict(pkg['model'], strict=True)
            print(f"   [Log] Model w/o EMA Weights loaded in {time.time() - t_load_weights:.2f}s")
        else:
            rf_model.load_state_dict(pkg, strict=True)
            
        # Get Vector Field for Attack
        if IF_REFLOW:
            vector_field = rf_model.model.model
            # vector_field = rf_model.model_wrapper.rectified_flow.model
        else:
            vector_field = rf_model.model

        # --- A. Generate Samples (Library Method) ---
        print(f"   [Log] Generating {FID_SAMPLES} samples for FID...")
        t_sample_start = time.time()
        rf_model.eval()
        z0 = torch.randn(FID_SAMPLES, 3,64, 64, device=DEVICE)
        
        # Batch generation to avoid OOM
        generated_batches = []
        gen_loader = DataLoader(z0, batch_size=BATCH_SIZE)
        
        for z_batch in gen_loader:
            with torch.no_grad():
                # rf_wrapper.sample output is [0, 1] according to your script
                # Note: 'steps=50' is likely the main time consumer here
                imgs_batch = rf_model.sample(noise=z_batch, steps=50, data_shape=(3, 64, 64))

                imgs_batch = imgs_batch * STD.to(imgs_batch.device) + MEAN.to(imgs_batch.device)
                imgs_batch = imgs_batch.clamp(0, 1) 
                # Convert to uint8 [0, 255] for FID
                imgs_uint8 = (imgs_batch * 255).clamp(0, 255).to(dtype=torch.uint8)
                generated_batches.append(imgs_uint8.cpu())
        
        fake_images_uint8 = torch.cat(generated_batches)
        print(f"   [Log] Sampling finished in {time.time() - t_sample_start:.2f}s")

        # Save Grid of first 16 images
        grid_img = make_grid(fake_images_uint8[:16].float() / 255.0, nrow=4, normalize=False)
        save_image(grid_img, os.path.join(img_dir, f'step_{step}.png'))

        # --- B. Calculate FIDs ---
        print("   [Log] Calculating FID Scores...")
        t_fid_calc = time.time()
        fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(DEVICE)
        
        def compute_fid(real_uint8, fake_uint8):
            fid_metric.reset()
            # Feed data in batches
            for i in range(0, len(real_uint8), BATCH_SIZE):
                fid_metric.update(real_uint8[i:i+BATCH_SIZE].to(DEVICE), real=True)
            for i in range(0, len(fake_uint8), BATCH_SIZE):
                fid_metric.update(fake_uint8[i:i+BATCH_SIZE].to(DEVICE), real=False)
            return fid_metric.compute().item()

        fid_train = compute_fid(real_train_uint8, fake_images_uint8)
        fid_val = compute_fid(real_val_uint8, fake_images_uint8)
        fid_full = compute_fid(real_full_uint8, fake_images_uint8)
        print(f"   [Log] FID Calculation finished in {time.time() - t_fid_calc:.2f}s")

        # --- C. MIA Attack (AUC) ---
        print("   [Log] Calculating MIA AUC...")
        auc_score = calculate_mia_auc(vector_field, loader_mia_train, loader_mia_val, DEVICE, ATTACK_T)

        print(f"Step {step}: FID(train)={fid_train:.2f} | FID(val)={fid_val:.2f} | FID(full)={fid_full:.2f} |AUC={auc_score:.4f}")
        print(f"   [Log] Total time for Checkpoint {step}: {time.time() - step_start_time:.2f}s")

        # Store
        results.append({
            'step': step,
            'fid_train': fid_train,
            'fid_val': fid_val,
            'fid_full': fid_full,
            'auc': auc_score
        })

        # Save CSV incrementally
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)

    # 6. Generate Dual-Axis Plot
    print("[Log] Generating Final Plots...")
    df = pd.read_csv(csv_path)
    df = df.sort_values('step')

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot FIDs on Left Y-Axis
    ax1.set_xlabel('Step')
    ax1.set_ylabel('FID Score (Lower is Better)', color='tab:blue')
    l1, = ax1.plot(df['step'], df['fid_train'], label='FID (Train)', color='tab:blue', linestyle='--', alpha=0.6)
    l2, = ax1.plot(df['step'], df['fid_val'], label='FID (Val)', color='tab:cyan', linestyle='--', alpha=0.6)
    l3, = ax1.plot(df['step'], df['fid_full'], label='FID (Full)', color='navy', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)

    # Plot AUC on Right Y-Axis
    ax2 = ax1.twinx()
    ax2.set_ylabel('MIA AUC (0.50 is Random)', color='tab:red')
    l4, = ax2.plot(df['step'], df['auc'], label='Attack AUC', color='tab:red', marker='o', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:red')

    # Legend
    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=4)

    plt.title(f'Training Dynamics: Generation Quality vs Privacy Leakage')
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")
    print(f"Evaluation Complete. Total Runtime: {time.time() - start_total_time:.2f}s")

if __name__ == "__main__":
    main()