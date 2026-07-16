import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow
from torchdiffeq import odeint # Use standard odeint for inference, not adjoint
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score # Added for AUC calculation

# --- Configuration ---
# CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/reflow_stage2/checkpoint.70000.pt'
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member/checkpoint.500000.pt'
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

BATCH_SIZE = 64 # You can likely increase this now with fixed steps
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

# --- Wrapper for ODE Solver ---
class ODEFunc(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.nfe = 0

    def forward(self, t, states):
        self.nfe += 1
        x = states[0]
        
        # We need gradients for X to calculate the Trace, 
        # even if the global context is no_grad
        with torch.enable_grad():
            x.requires_grad_(True)
            t_tensor = torch.ones(x.shape[0], device=x.device) * t
            
            # Get velocity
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
            
        return v, -tr_jacobian

@torch.no_grad()
def calculate_log_likelihood(model, dataloader, device, steps=50):
    """
    Computes Log Likelihood using a fixed-step RK4 solver.
    Returns: numpy array of log-likelihoods for every sample in the dataloader.
    """
    model.eval()
    ode_func = ODEFunc(model).to(device)
    
    all_scores = [] # Store individual scores here
    
    # --- Speed Optimization: Fixed Time Grid ---
    # We define exactly where the solver should step.
    # 50 steps from 1.0 down to 0.0
    integration_times = torch.linspace(1.0, 0.0, steps).to(device)

    print(f"Calculating Likelihood with fixed-step RK4 ({steps} steps)...")
    
    for batch_idx, img in tqdm(enumerate(dataloader), total=len(dataloader)):
        img = img.to(device)
        batch_size = img.shape[0]
        
        delta_logp = torch.zeros(batch_size, device=device)
        
        # Solve ODE using 'rk4' (Runge-Kutta 4th order)
        # It will evaluate exactly at the points in integration_times
        state = odeint(
            ode_func,
            (img, delta_logp),
            integration_times,
            method='rk4',
            rtol=1e-3, # Relaxed tolerances (ignored by fixed grid usually, but good safety)
            atol=1e-3
        )
        
        # Extract results at the final time step (index -1)
        z_0 = state[0][-1]
        delta_logp_final = state[1][-1]
        
        # 1. log p_0(z_0) -> Standard Normal
        d = np.prod(z_0.shape[1:])
        log_p_0 = -0.5 * torch.sum(z_0**2, dim=[1, 2, 3]) - (d / 2.0) * np.log(2 * np.pi)
        
        # 2. Total Log Likelihood
        log_prob = log_p_0 - delta_logp_final
        
        # Store individual scores
        all_scores.extend(log_prob.cpu().numpy())

    return np.array(all_scores)

def main():
    # --- 1. Load Model ---
    base_model = Unet(
        dim = 128,
        dim_mults = (1, 2, 2, 2),
        channels = 3,
        flash_attn = True,
        dropout = 0.1
    )
    # rf_model = RectifiedFlow(base_model)
    rf_model = RectifiedFlow(base_model, data_shape=(3, 32, 32))
    # rf_model = Reflow(rf_model)

    
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if 'model' in checkpoint:
        rf_model.load_state_dict(checkpoint['model'], strict=True)
    else:
        rf_model.load_state_dict(checkpoint, strict=True)

    rf_model.to(DEVICE)
    # model_vector_field = rf_model.model.model
    model_vector_field = rf_model.model

    # --- 2. Load Data ---
    # transform = transforms.Compose([transforms.ToTensor()])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),  
                                    ])
    
    # Use Full Dataset or Large Subset
    # train_set = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    # val_set = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=transform)
    
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    N_SAMPLES = 500
    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()[:N_SAMPLES]
    mia_val_idxs = split["mia_eval_idxs"].tolist()[:N_SAMPLES]

    train_subset = torch.utils.data.Subset(full_train, mia_train_idxs)
    val_subset = torch.utils.data.Subset(full_train, mia_val_idxs)

    train_subset = DropLabelsDataset(train_subset)
    val_subset = DropLabelsDataset(val_subset)
    
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 3. Compute Metrics ---
    # Using 50 steps is a good balance of speed vs accuracy for Rectified Flow
    print("\n--- Computing Likelihood for Held-Out Set (Validation) ---")
    val_scores = calculate_log_likelihood(model_vector_field, val_loader, DEVICE, steps=50)
    
    print("\n--- Computing Likelihood for Member Set (Train) ---")
    train_scores = calculate_log_likelihood(model_vector_field, train_loader, DEVICE, steps=50)
    
    # Calculate Means
    val_ll = np.mean(val_scores)
    train_ll = np.mean(train_scores)
    
    # Calculate AUC
    # Members (Train) are class 1, Non-Members (Val) are class 0
    # Higher Likelihood indicates Membership -> Use scores directly
    y_true = np.concatenate([np.ones(len(train_scores)), np.zeros(len(val_scores))])
    y_scores = np.concatenate([train_scores, val_scores])
    
    auc_score = roc_auc_score(y_true, y_scores)
    
    print("\n" + "="*30)
    print(f"Results (N={N_SAMPLES}):")
    print(f"Train (Member) Mean Log-Likelihood: {train_ll:.4f}")
    print(f"Val (Held-out) Mean Log-Likelihood: {val_ll:.4f}")
    print(f"Difference (Gap): {train_ll - val_ll:.4f}")
    print("-" * 30)
    print(f"MIA Attack AUC: {auc_score:.4f}")
    print("="*30)

if __name__ == "__main__":
    main()