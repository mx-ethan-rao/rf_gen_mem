import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet
from torchdiffeq import odeint 
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
import random

# ==========================================
#               CONFIGURATION
# ==========================================
# Path to the model trained on Split A (Members)
CHECKPOINT_A_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member/checkpoint.300000.pt' 

# Path to the model trained on Split B (Non-Members/Reference)
# You need to point this to your second model trained on the other split
CHECKPOINT_B_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_held_out/checkpoint.300000.pt' 

# Shared configs
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'
BATCH_SIZE = 32 # Smaller batch size for ODE solver (memory heavy)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# How many samples to test? (Set to None for full dataset)
# 500 members + 500 non-members is usually enough for a statistically significant result
NUM_TEST_SAMPLES = 500 

# ==========================================
#             HELPER CLASSES
# ==========================================

class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

class ODEFunc(nn.Module):
    """
    Computes velocity (v) and the Trace of the Jacobian (divergence)
    required for Log-Likelihood calculation.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.nfe = 0

    def forward(self, t, states):
        self.nfe += 1
        x = states[0]
        
        with torch.enable_grad():
            x.requires_grad_(True)
            t_tensor = torch.ones(x.shape[0], device=x.device) * t
            
            # Get velocity from model
            v = self.model(x, t_tensor)
            
            # Hutchinson's Trace Estimator
            noise = torch.randn_like(x)
            v_jvp = torch.autograd.grad(
                outputs=v,
                inputs=x,
                grad_outputs=noise,
                create_graph=True,
                retain_graph=True
            )[0]
            
            tr_jacobian = torch.sum(v_jvp * noise, dim=[1, 2, 3])
            
        # d(log p) / dt = - div(v)
        return v, -tr_jacobian

# ==========================================
#             CORE LOGIC
# ==========================================

@torch.no_grad()
def calculate_calibrated_scores(model_a, model_b, dataloader, device, steps=50):
    """
    Computes Score = LL_A(x) - LL_B(x) for every image in the dataloader.
    """
    model_a.eval()
    model_b.eval()
    
    ode_func_a = ODEFunc(model_a).to(device)
    ode_func_b = ODEFunc(model_b).to(device)
    
    integration_times = torch.linspace(1.0, 0.0, steps).to(device)
    
    all_scores = []
    
    print(f"Running LiRA Attack (Steps={steps})...")
    
    for batch_idx, img in tqdm(enumerate(dataloader), total=len(dataloader)):
        print(f"\nProcessing Batch {batch_idx+1}/{len(dataloader)}...")
        img = img.to(device)
        batch_size = img.shape[0]
        
        # --- 1. Run Model A (Target) ---
        delta_logp = torch.zeros(batch_size, device=device)
        state_a = odeint(
            ode_func_a, (img, delta_logp), integration_times,
            method='rk4', rtol=1e-3, atol=1e-3
        )
        z0_a = state_a[0][-1]
        delta_a = state_a[1][-1]
        
        # Log P0 (Gaussian)
        d = np.prod(z0_a.shape[1:])
        log_p0_a = -0.5 * torch.sum(z0_a**2, dim=[1, 2, 3]) - (d / 2.0) * np.log(2 * np.pi)
        ll_a = log_p0_a - delta_a # Subtract delta because integrating backwards

        # --- 2. Run Model B (Reference) ---
        delta_logp = torch.zeros(batch_size, device=device)
        state_b = odeint(
            ode_func_b, (img, delta_logp), integration_times,
            method='rk4', rtol=1e-3, atol=1e-3
        )
        z0_b = state_b[0][-1]
        delta_b = state_b[1][-1]
        
        d = np.prod(z0_b.shape[1:])
        log_p0_b = -0.5 * torch.sum(z0_b**2, dim=[1, 2, 3]) - (d / 2.0) * np.log(2 * np.pi)
        ll_b = log_p0_b - delta_b

        # --- 3. Compute Score ---
        # Score > 0 implies x belongs to A
        # Score < 0 implies x belongs to B
        print(f"Batch {batch_idx+1}: Mean LL_A={ll_a.mean().item():.4f}, Mean LL_B={ll_b.mean().item():.4f}")
        scores = ll_a - ll_b
        all_scores.append(scores.cpu())

    return torch.cat(all_scores)

def load_model_from_checkpoint(path, device):
    print(f"Loading model from {path}...")
    # Exact structure from your training code
    base_model = Unet(
        dim = 128,
        dim_mults = (1, 2, 2, 2),
        channels = 3,
        flash_attn = True,
        dropout = 0.1
    )
    rf_model = RectifiedFlow(base_model)
    
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    rf_model.load_state_dict(state_dict)
    rf_model.to(device)
    
    # Return the inner Unet (vector field)
    return rf_model.model 

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    # --- 1. Load Data Splits ---
    print(f"Loading splits from {SPLIT_FILE}...")
    split = np.load(SPLIT_FILE)
    
    # Indices belonging to Split A (Members of Model A)
    idxs_a = split["mia_train_idxs"].tolist() 
    # Indices belonging to Split B (Members of Model B / Non-Members of A)
    idxs_b = split["mia_eval_idxs"].tolist()

    # Limit sample size for speed
    if NUM_TEST_SAMPLES is not None:
        idxs_a = random.sample(idxs_a, NUM_TEST_SAMPLES)
        idxs_b = random.sample(idxs_b, NUM_TEST_SAMPLES)
    
    print(f"Test Set: {len(idxs_a)} Members vs {len(idxs_b)} Non-Members")

    # --- 2. Prepare Datasets ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),  
                                    ])
    full_dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    
    # Create distinct sets
    set_members = Subset(full_dataset, idxs_a)
    set_non_members = Subset(full_dataset, idxs_b)
    
    loader_members = DataLoader(DropLabelsDataset(set_members), batch_size=BATCH_SIZE, shuffle=False)
    loader_non_members = DataLoader(DropLabelsDataset(set_non_members), batch_size=BATCH_SIZE, shuffle=False)

    # --- 3. Load Models ---
    model_a = load_model_from_checkpoint(CHECKPOINT_A_PATH, DEVICE)
    model_b = load_model_from_checkpoint(CHECKPOINT_B_PATH, DEVICE)

    # --- 4. Run Attack ---
    print("\n--- Scoring Members (Split A) ---")
    # Expectation: LL_A high, LL_B low -> Score positive
    scores_member = calculate_calibrated_scores(model_a, model_b, loader_members, DEVICE)
    
    print("\n--- Scoring Non-Members (Split B) ---")
    # Expectation: LL_A low, LL_B high -> Score negative
    scores_non_member = calculate_calibrated_scores(model_a, model_b, loader_non_members, DEVICE)

    # --- 5. Analysis & Metrics ---
    mean_member = scores_member.mean().item()
    mean_non_member = scores_non_member.mean().item()
    
    print("\n" + "="*40)
    print("MEMBERSHIP INFERENCE RESULTS")
    print("="*40)
    print(f"Mean Score (Members):     {mean_member:.4f}")
    print(f"Mean Score (Non-Members): {mean_non_member:.4f}")
    print(f"Gap (Signal Strength):    {mean_member - mean_non_member:.4f}")
    
    # Calculate AUC
    y_true = np.concatenate([np.ones(len(scores_member)), np.zeros(len(scores_non_member))])
    y_scores = np.concatenate([scores_member.numpy(), scores_non_member.numpy()])
    
    auc = roc_auc_score(y_true, y_scores)
    print(f"\nAttack AUC: {auc:.4f}")
    
    if auc > 0.55:
        print(">> SUCCESS: The attack is distinguishing members from non-members.")
    elif auc < 0.45:
        print(">> WARNING: AUC < 0.5. The signal might be inverted (check signs).")
    else:
        print(">> FAILURE: The model is not leaking membership information (AUC ~ 0.5).")
    print("="*40)

if __name__ == "__main__":
    main()