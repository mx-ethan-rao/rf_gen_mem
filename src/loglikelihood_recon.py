import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet
from torchdiffeq import odeint
import numpy as np
from tqdm import tqdm
import os
import zlib
import matplotlib.pyplot as plt
import scipy.stats as stats

# --- Configuration ---
THREAT_CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member/checkpoint.500000.pt'
REF_CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_val/checkpoint.210000.pt' # Ensure this points to your reference model
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

ATTACK_T = 0.5
BATCH_SIZE = 32 # Kept at 32 to manage VRAM with n_trace_samples=3
N_SAMPLES = 500
ODE_STEPS = 100
N_TRACE_SAMPLES = 3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

# --- 2. Exact ODE Function from your script ---
class ODEFunc(nn.Module):
    def __init__(self, model, n_trace_samples=1):
        super().__init__()
        self.model = model
        self.n_trace_samples = n_trace_samples
        self.nfe = 0

    def forward(self, t, states):
        self.nfe += 1
        x = states[0]
        
        with torch.enable_grad():
            x = x.detach()
            x.requires_grad_(True) 
            t_tensor = torch.ones(x.shape[0], device=x.device) * t
            
            v = self.model(x, t_tensor)
            
            tr_accum = 0.0
            for _ in range(self.n_trace_samples):
                epsilon = torch.randn_like(x)
                v_jvp = torch.autograd.grad(
                    outputs=v, inputs=x, grad_outputs=epsilon,
                    create_graph=True, retain_graph=True
                )[0]
                tr_accum += torch.sum(v_jvp * epsilon, dim=[1, 2, 3])
            
            tr_jacobian = tr_accum / self.n_trace_samples

        return v, -tr_jacobian

# --- Helpers ---
def load_model(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}...")
    base_model = Unet(dim=128, dim_mults=(1, 2, 2, 2), channels=3, flash_attn=True, dropout=0.1)
    rf_model = RectifiedFlow(base_model, data_shape=(3, 32, 32))
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    if 'model' in checkpoint:
        rf_model.load_state_dict(checkpoint['model'], strict=True)
    else:
        rf_model.load_state_dict(checkpoint, strict=True)
    rf_model.to(DEVICE)
    rf_model.eval()
    return rf_model.model

@torch.no_grad()
def evaluate_batch(threat_model, ref_model, img, t_val, ode_steps):
    batch_size = img.shape[0]
    
    # 1. Invertibility (MSE) via Threat Model
    epsilon = torch.randn_like(img)
    t_batch = torch.ones(batch_size, device=img.device) * t_val
    t_expanded = t_batch.view(-1, 1, 1, 1)
    
    img_t = t_expanded * img + (1 - t_expanded) * epsilon
    v_pred = threat_model(img_t, t_batch)
    img_recon = v_pred + epsilon
    mse = (img - img_recon).pow(2).mean(dim=[1, 2, 3]).cpu().numpy()
    
    # 2. Log Likelihood via Reference Model 
    ode_func = ODEFunc(ref_model, n_trace_samples=N_TRACE_SAMPLES).to(img.device)
    integration_times = torch.linspace(1.0, 0.0, ode_steps).to(img.device)
    delta_logp = torch.zeros(batch_size, device=img.device)
    
    state = odeint(
        ode_func, (img, delta_logp), integration_times,
        method='rk4', rtol=1e-5, atol=1e-5
    )
    
    z_0 = state[0][-1]
    delta_logp_final = state[1][-1]
    
    d = np.prod(z_0.shape[1:])
    log_p_prior = -0.5 * torch.sum(z_0**2, dim=[1, 2, 3]) - (d / 2.0) * np.log(2 * np.pi)
    log_prob = (log_p_prior - delta_logp_final).cpu().numpy()
    
    # 3. Complexity (Zlib Nats)
    img_cpu = img.detach().cpu()
    complexities = []
    for i in range(batch_size):
        img_uint8 = ((img_cpu[i].numpy() * 0.5 + 0.5) * 255).astype(np.uint8)
        zlib_bytes = len(zlib.compress(img_uint8.tobytes()))
        zlib_nats = zlib_bytes * 8 * np.log(2)
        complexities.append(zlib_nats)
    complexities = np.array(complexities)
    
    return mse, complexities, log_prob

def analyze_and_plot(mse, comp, ll, labels):
    mse, comp, ll, labels = np.array(mse), np.array(comp), np.array(ll), np.array(labels)
    members, non_members = labels == 1, labels == 0
    
    # --- Correlations ---
    pearson_ll_mse, p_ll_mse = stats.pearsonr(ll, mse)
    spearman_ll_mse, _ = stats.spearmanr(ll, mse)
    
    pearson_comp_mse, p_comp_mse = stats.pearsonr(comp, mse)
    spearman_comp_mse, _ = stats.spearmanr(comp, mse)

    print("\n" + "="*50)
    print("CORRELATION ANALYSIS")
    print("="*50)
    print(f"Log-Likelihood vs. Recon MSE:")
    print(f"  Pearson r:  {pearson_ll_mse:.4f} (p-val: {p_ll_mse:.4e})")
    print(f"  Spearman r: {spearman_ll_mse:.4f}")
    print(f"\nImage Complexity (Zlib) vs. Recon MSE:")
    print(f"  Pearson r:  {pearson_comp_mse:.4f} (p-val: {p_comp_mse:.4e})")
    print(f"  Spearman r: {spearman_comp_mse:.4f}")
    print("="*50)

    # --- Plot 1: Likelihood vs MSE ---
    plt.figure(figsize=(10, 6))
    plt.scatter(ll[members], mse[members], alpha=0.5, s=15, label='Members (Train)', color='blue')
    plt.scatter(ll[non_members], mse[non_members], alpha=0.5, s=15, label='Non-Members (Val)', color='orange')
    plt.xlabel('Log-Likelihood (Reference Model)')
    plt.ylabel('Reconstruction MSE (Threat Model)')
    plt.title(f'Log-Likelihood vs. Invertibility (r={pearson_ll_mse:.2f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('likelihood_vs_mse.png', dpi=300, bbox_inches='tight')
    print("Saved -> likelihood_vs_mse.png")

    # --- Plot 2: Complexity vs MSE ---
    plt.figure(figsize=(10, 6))
    plt.scatter(comp[members], mse[members], alpha=0.5, s=15, label='Members (Train)', color='blue')
    plt.scatter(comp[non_members], mse[non_members], alpha=0.5, s=15, label='Non-Members (Val)', color='orange')
    plt.xlabel('Zlib Complexity (Nats)')
    plt.ylabel('Reconstruction MSE (Threat Model)')
    plt.title(f'Complexity vs. Invertibility (r={pearson_comp_mse:.2f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('complexity_vs_mse.png', dpi=300, bbox_inches='tight')
    print("Saved -> complexity_vs_mse.png")

# --- Main Execution ---
def main():
    threat_model = load_model(THREAT_CHECKPOINT_PATH)
    ref_model = load_model(REF_CHECKPOINT_PATH)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    
    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()[:N_SAMPLES]
    mia_val_idxs = split["mia_eval_idxs"].tolist()[:N_SAMPLES]

    train_subset = torch.utils.data.Subset(full_train, mia_train_idxs)
    val_subset = torch.utils.data.Subset(full_train, mia_val_idxs)

    train_loader = DataLoader(DropLabelsDataset(train_subset), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(DropLabelsDataset(val_subset), batch_size=BATCH_SIZE, shuffle=False)

    all_mse, all_comp, all_ll, all_labels = [], [], [], []

    print("\n--- Evaluating Member Data (Train) ---")
    for img in tqdm(train_loader):
        img = img.to(DEVICE)
        mse, comp, ll = evaluate_batch(threat_model, ref_model, img, ATTACK_T, ODE_STEPS)
        all_mse.extend(mse)
        all_comp.extend(comp)
        all_ll.extend(ll)
        all_labels.extend([1] * len(mse))

    print("\n--- Evaluating Non-Member Data (Val) ---")
    for img in tqdm(val_loader):
        img = img.to(DEVICE)
        mse, comp, ll = evaluate_batch(threat_model, ref_model, img, ATTACK_T, ODE_STEPS)
        all_mse.extend(mse)
        all_comp.extend(comp)
        all_ll.extend(ll)
        all_labels.extend([0] * len(mse))

    analyze_and_plot(all_mse, all_comp, all_ll, all_labels)

if __name__ == "__main__":
    main()