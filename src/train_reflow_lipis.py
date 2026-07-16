import torch
from rectified_flow_pytorch import RectifiedFlow, Unet, ImageDataset, ReflowLPIPSTrainer
# Import our new trainer
import os
import glob
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import Subset
from torch.utils.data import Dataset

class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img
    
def find_latest_checkpoint(folder):
    search_path = os.path.join(folder, "checkpoint.*.pt")
    files = glob.glob(search_path)
    if not files: return None
    try:
        # Sort by step number
        return max(files, key=lambda f: int(f.split('.')[-2]))
    except ValueError:
        return max(files, key=os.path.getmtime)

def main():
    # --- Paths ---
    DATA_ROOT = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
    ROOT_DIR = '/cranberry/ethanrao/RF/CIFAR10'
    SPLIT_FILE = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'
    STAGE1_CHECKPOINT_DIR = os.path.join(ROOT_DIR, 'checkpoints', 'rf_stage1_gs_member')
    
    # Output for Stage 2 (LPIPS)
    OUTPUT_CHECKPOINTS = os.path.join(ROOT_DIR, 'checkpoints', 'reflow_lpips_stage2_gs_member')
    OUTPUT_RESULTS = os.path.join(ROOT_DIR, 'results', 'reflow_lpips_stage2_gs_member')

    # --- Hyperparameters ---
    TOTAL_STEPS = 50000 # LPIPS is stable, can run longer if needed
    BATCH_SIZE = 128
    LR = 2e-4 # Standard stable LR
    
    # --- 1. Init Base Model with LPIPS Loss ---
    print("Initializing Stage 1 Model with LPIPS Loss...")
    
    base_unet = Unet(
        dim=128, 
        dim_mults=(1, 2, 2, 2), 
        channels=3, 
        flash_attn=True, 
        dropout=0.1
    )

    # CRITICAL CHANGE: Use 'pseudo_huber_with_lpips'
    # This automatically enables VGG-based perceptual loss
    base_rf = RectifiedFlow(
        base_unet, 
        data_shape=(3, 32, 32),
        loss_fn = 'pseudo_huber_with_lpips',
        loss_fn_kwargs = dict(
            lpips_kwargs = dict(vgg_weights = 'DEFAULT')
        ),
        noise_schedule = lambda t: t,
        time_distribution = 'exponential',
    )

    # --- 2. Load Teacher Weights ---
    ckpt = find_latest_checkpoint(STAGE1_CHECKPOINT_DIR)
    if not ckpt: raise FileNotFoundError("No Stage 1 checkpoint found.")
    
    print(f"Loading Teacher from: {ckpt}")
    pkg = torch.load(ckpt, map_location='cpu')
    
    if 'ema_model' in pkg and pkg['ema_model']:
        print(">> Loading EMA weights")
        sd = pkg['ema_model']
        sd = {k.replace('ema_model.', ''): v for k, v in sd.items() if k.startswith('ema_model.')} or sd
        base_rf.load_state_dict(sd)
    else:
        print(">> Loading Standard weights")
        base_rf.load_state_dict(pkg['model'])

    # --- 3. Initialize Dataset ---
    # Kept for consistency and potential future use, though LPIPS Reflow is self-supervised
    print(f"Initializing Dataset from {DATA_ROOT}...")
    
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])
    full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform)
    
    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()

    train_dataset = Subset(full_train, mia_train_idxs)
    train_dataset = DropLabelsDataset(train_dataset)

    # --- 4. Initialize Trainer ---
    print("Initializing ReflowLPIPSTrainer...")
    trainer = ReflowLPIPSTrainer(
        rectified_flow=base_rf,
        dataset=train_dataset,
        num_train_steps=TOTAL_STEPS,
        batch_size=BATCH_SIZE,
        learning_rate=LR,
        checkpoints_folder=OUTPUT_CHECKPOINTS,
        results_folder=OUTPUT_RESULTS,
        checkpoint_every=500,
        save_results_every=500,
    )

    # --- 5. Start Training ---
    print("Starting Stable Reflow+LPIPS Training...")
    trainer.forward()

if __name__ == "__main__":
    main()