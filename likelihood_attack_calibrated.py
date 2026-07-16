import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from rectified_flow_pytorch import RectifiedFlow, Unet, Reflow
from torchdiffeq import odeint
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
import io
from PIL import Image

# --- Configuration ---
CHECKPOINT_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member/checkpoint.500000.pt'
DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

BATCH_SIZE = 64
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# CIFAR10 normalization: Normalize((0.5,)*3, (0.5,)*3) -> [-1, 1]
MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
STD  = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img


class ODEFunc(nn.Module):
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
            v = self.model(x, t_tensor)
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


def get_complexity_scores(images_tensor):
    """
    JPEG file size as a proxy for image complexity.
    images_tensor: [B, C, H, W] normalized to [-1, 1]
    """
    mean = MEAN.to(images_tensor.device)
    std  = STD.to(images_tensor.device)
    imgs_uint8 = ((images_tensor * std + mean) * 255).clamp(0, 255).byte().cpu()

    complexities = []
    for i in range(imgs_uint8.shape[0]):
        img_np = imgs_uint8[i].permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(img_np)
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=85)
        complexities.append(len(buf.getvalue()))
    return torch.tensor(complexities, dtype=torch.float)


@torch.no_grad()
def calculate_likelihood_and_complexity(model, dataloader, device, steps=50):
    """
    Returns:
        log_likelihoods  : np.array, log p(x) per sample
        complexities     : np.array, JPEG file size per sample
        calibrated_scores: np.array, log p(x) / complexity(x) per sample
    """
    model.eval()
    ode_func = ODEFunc(model).to(device)
    integration_times = torch.linspace(1.0, 0.0, steps).to(device)

    all_log_likelihoods = []
    all_complexities = []

    print(f"Calculating Calibrated Likelihood ({steps} RK4 steps)...")

    for img in tqdm(dataloader):
        img = img.to(device)
        batch_size = img.shape[0]

        delta_logp = torch.zeros(batch_size, device=device)
        state = odeint(
            ode_func,
            (img, delta_logp),
            integration_times,
            method='rk4',
            rtol=1e-3,
            atol=1e-3
        )

        z_0 = state[0][-1]
        delta_logp_final = state[1][-1]

        d = np.prod(z_0.shape[1:])
        log_p_0 = -0.5 * torch.sum(z_0**2, dim=[1, 2, 3]) - (d / 2.0) * np.log(2 * np.pi)
        log_prob = log_p_0 - delta_logp_final

        complexity = get_complexity_scores(img)

        all_log_likelihoods.extend(log_prob.cpu().numpy())
        all_complexities.extend(complexity.numpy())

    log_likelihoods = np.array(all_log_likelihoods)
    complexities    = np.array(all_complexities)
    calibrated      = log_likelihoods / complexities

    return log_likelihoods, complexities, calibrated


def compute_tpr_at_fpr(y_true, y_scores, target_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    return float(np.interp(target_fpr, fpr, tpr))


def main():
    # --- Load Model ---
    base_model = Unet(
        dim=128,
        dim_mults=(1, 2, 2, 2),
        channels=3,
        flash_attn=True,
        dropout=0.1
    )
    rf_model = RectifiedFlow(base_model, data_normalize_fn=None, data_shape=(3, 32, 32))

    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if 'model' in checkpoint:
        rf_model.load_state_dict(checkpoint['model'], strict=True)
    else:
        rf_model.load_state_dict(checkpoint, strict=True)

    rf_model.to(DEVICE)
    model_vector_field = rf_model.model

    # --- Load Data ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])

    N_SAMPLES = 500
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()[:N_SAMPLES]
    mia_val_idxs   = split["mia_eval_idxs"].tolist()[:N_SAMPLES]

    train_loader = DataLoader(
        DropLabelsDataset(torch.utils.data.Subset(full_train, mia_train_idxs)),
        batch_size=BATCH_SIZE, shuffle=False
    )
    val_loader = DataLoader(
        DropLabelsDataset(torch.utils.data.Subset(full_train, mia_val_idxs)),
        batch_size=BATCH_SIZE, shuffle=False
    )

    # --- Compute Scores ---
    print("\n--- Member Set (Train) ---")
    tr_ll, tr_comp, tr_cal = calculate_likelihood_and_complexity(model_vector_field, train_loader, DEVICE)

    print("\n--- Held-Out Set (Val) ---")
    val_ll, val_comp, val_cal = calculate_likelihood_and_complexity(model_vector_field, val_loader, DEVICE)

    # --- MIA Evaluation ---
    y_true = np.concatenate([np.ones(len(tr_ll)), np.zeros(len(val_ll))])

    # Higher likelihood / calibrated score -> more likely member
    scores_ll  = np.concatenate([tr_ll,  val_ll])
    scores_cal = np.concatenate([tr_cal, val_cal])

    auc_ll  = roc_auc_score(y_true, scores_ll)
    auc_cal = roc_auc_score(y_true, scores_cal)

    tpr_ll  = compute_tpr_at_fpr(y_true, scores_ll,  target_fpr=0.01)
    tpr_cal = compute_tpr_at_fpr(y_true, scores_cal, target_fpr=0.01)

    print("\n" + "="*50)
    print(f"Results (N={N_SAMPLES})")
    print("="*50)
    print(f"Raw Likelihood          - AUC: {auc_ll:.4f} | TPR@1%FPR: {tpr_ll:.4f}")
    print(f"Calibrated (LL/Cmplx)   - AUC: {auc_cal:.4f} | TPR@1%FPR: {tpr_cal:.4f}")
    print("-"*50)
    print(f"Train mean LL:      {np.mean(tr_ll):.2f}  |  Val mean LL:  {np.mean(val_ll):.2f}")
    print(f"Train mean Cmplx:   {np.mean(tr_comp):.1f} |  Val mean Cmplx: {np.mean(val_comp):.1f}")
    print(f"Train mean Cal:     {np.mean(tr_cal):.4f} |  Val mean Cal: {np.mean(val_cal):.4f}")
    if auc_cal > auc_ll:
        print(f"\n>> Calibration improved AUC by +{auc_cal - auc_ll:.4f}")
    else:
        print(f"\n>> Calibration did not improve AUC ({auc_cal - auc_ll:+.4f})")
    print("="*50)


if __name__ == "__main__":
    main()
