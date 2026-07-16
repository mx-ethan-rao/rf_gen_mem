import torch
from torch.utils.data import Dataset, DataLoader
from rectified_flow_pytorch import RectifiedFlow, Unet, Trainer
from rectified_flow_pytorch.rectified_flow import cycle, divisible_by, exists
import torchvision
import torchvision.transforms as transforms
import os
import csv
import numpy as np
from torch.utils.data import Subset
from pathlib import Path
import re

# --- Essential Wrapper to Strip Labels ---
class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

# --- Subclassed Trainer to add CSV Logging, Validation, and Resume ---
class LoggedTrainer(Trainer):
    def __init__(self, *args, val_dataset=None, resume_from=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.val_loader = None
        if val_dataset:
            # val_loader doesn't need to be prepared by accelerator 
            # if we move batches to device manually in calculate_val_loss
            self.val_loader = DataLoader(val_dataset, batch_size=kwargs.get('batch_size', 128), shuffle=False)
        
        self.start_step = 0
        
        if resume_from:
            self.load_checkpoint(resume_from)

        if self.is_main:
            self.csv_path = os.path.join(self.results_folder, 'loss_log.csv')
            # Only write header if we are NOT resuming, or if file doesn't exist
            if not resume_from or not os.path.exists(self.csv_path):
                with open(self.csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['step', 'train_loss', 'val_loss'])

    def load_checkpoint(self, path):
        """
        Custom load function to handle DDP correctly and parse start step.
        """
        path = Path(path)
        if not path.exists():
            # Try looking in checkpoints folder if absolute path not found
            path = self.checkpoints_folder / path
            
        if not path.exists():
            print(f"!! Checkpoint not found at {path}, starting from scratch !!")
            return

        print(f"Loading checkpoint from {path}...")
        
        # Load map_location=device to ensure all ranks load the data
        load_package = torch.load(path, map_location=self.accelerator.device)

        # 1. Load Model (Unwrap to be safe with DDP/Accelerate)
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(load_package["model"], strict=True)
        
        # 2. Load EMA (Only needed on main process usually, as per original Trainer logic)
        if self.is_main and exists(self.ema_model) and "ema_model" in load_package:
            if load_package["ema_model"] is not None:
                self.ema_model.load_state_dict(load_package["ema_model"])
        
        # 3. Load Optimizer
        # Note: If changing LR or optimizer params, this might overwrite them.
        try:
            self.optimizer.load_state_dict(load_package["optimizer"])
        except Exception as e:
            print(f"Warning: Failed to load optimizer state (might be due to LR change?): {e}")

        # 4. Parse Step
        # Assumes format "checkpoint.1000.pt" or similar
        try:
            # simple regex to find the last number in the filename
            step_match = re.search(r'(\d+)', path.stem)
            if step_match:
                self.start_step = int(step_match.group(1))
                print(f"Resuming from step {self.start_step}")
            else:
                print("Could not parse step from filename, defaulting to 0 but keeping weights.")
        except Exception:
            print("Error parsing step from filename.")

    @torch.no_grad()
    def calculate_val_loss(self):
        self.model.eval()
        total_val_loss = 0
        num_batches = 0
        device = self.accelerator.device
        for data in self.val_loader:
            data = data.to(device)
            loss = self.model(data)
            total_val_loss += loss.item()
            num_batches += 1
        self.model.train()
        return total_val_loss / num_batches if num_batches > 0 else 0

    def forward(self):
        dl = cycle(self.dl)
        
        # If resuming, we need to fast-forward the dataloader or just accept 
        # that we are restarting the epoch. For infinite `cycle`, it doesn't matter much.
        
        print(f"Training starting/resuming from step {self.start_step} to {self.num_train_steps}")

        for ind in range(self.start_step, self.num_train_steps):
            step = ind + 1
            self.model.train()
            data = next(dl)

            if self.return_loss_breakdown:
                loss, loss_breakdown = self.model(data, return_loss_breakdown = True)
                self.log(loss_breakdown._asdict(), step = step)
            else:
                loss = self.model(data)

            self.accelerator.print(f'[{step}] loss: {loss.item():.3f}')

            self.accelerator.backward(loss)
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()

            if getattr(self.model, 'use_consistency', False):
                self.model.ema_model.update()
            if self.is_main and self.use_ema:
                self.ema_model.ema_model.data_shape = self.model.data_shape
                self.ema_model.update()

            if self.is_main:
                if divisible_by(step, self.save_results_every):
                    val_loss = self.calculate_val_loss() if self.val_loader else 0
                    self.accelerator.print(f'[{step}] loss: {loss.item():.3f} | val_loss: {val_loss:.3f}')
                    
                    with open(self.csv_path, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([step, f"{loss.item():.6f}", f"{val_loss:.6f}"])

                    sampled = self.sample(fname = str(self.results_folder / f'results.{step}.png'))
                    self.log_images(sampled, step = step)

                if divisible_by(step, self.checkpoint_every):
                    self.save(f'checkpoint.{step}.pt')

            self.accelerator.wait_for_everyone()

def main():
    # --- Configuration ---
    EXPERIMENT_NAME = 'rf_stage1_exp_alpha4'  # Change this for each experiment
    TOTAL_STEPS = 500000        
    BATCH_SIZE = 128
    LR = 3e-4
    DATA_ROOT = '/cranberry/ethanrao/RF/SVHN/data'
    SPLIT_FILE = '/cranberry/ethanrao/RF/SVHN/svhn_mia_split.npz'
    TIME_DISTRIBUTION = 'exponential'  # Options: 'uniform', 'exponential'
    TIME_DISTRIBUTION_PARAMS = {'alpha': 4.0}
    
    # --- Resume Config ---
    # Set this to the path of the .pt file (e.g., 'checkpoint.10000.pt') 
    # or None to start fresh.
    # RESUME_PATH = '/cranberry/ethanrao/RF/CIFAR10/checkpoints/rf_stage1_gs_member_expo_pdf_2_4_6/checkpoint.200000.pt'
    RESUME_PATH = None
    # Example: RESUME_PATH = 'checkpoint.50000.pt' (will look in experiment folder if relative)
    
    # --- 1. Define Model ---
    model = Unet(
        dim = 128,
        dim_mults = (1, 2, 2, 2),
        channels = 3,
        flash_attn = True,
        dropout = 0.1,
    )
    if TIME_DISTRIBUTION == 'uniform':
        rf_model = RectifiedFlow(model, data_normalize_fn=None)
    else:
        rf_model = RectifiedFlow(model, data_normalize_fn=None, time_distribution=TIME_DISTRIBUTION, time_distribution_params=TIME_DISTRIBUTION_PARAMS)

    # --- 2. Define Datasets ---
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4377, 0.4438, 0.4728), std=(0.1980, 0.2010, 0.1970)),  
        
    ])
    
    # Standard Training Set (50k images)
    full_train = torchvision.datasets.SVHN(root=DATA_ROOT, split='train', download=True, transform=transform)

    
    split = np.load(SPLIT_FILE)
    mia_train_idxs = split["mia_train_idxs"].tolist()
    mia_val_idxs = split["mia_eval_idxs"].tolist()

    train_dataset = Subset(full_train, mia_train_idxs)
    val_dataset = Subset(full_train, mia_val_idxs)
    
    train_dataset = DropLabelsDataset(train_dataset)
    val_dataset = DropLabelsDataset(val_dataset)

    # --- 3. Initialize Trainer ---
    trainer = LoggedTrainer(
        rectified_flow = rf_model,
        dataset = train_dataset,
        val_dataset = val_dataset,
        num_train_steps = TOTAL_STEPS,
        batch_size = BATCH_SIZE,
        learning_rate = LR,
        checkpoints_folder = f'/cranberry/ethanrao/RF/SVHN/checkpoints/{EXPERIMENT_NAME}',
        results_folder = f'/cranberry/ethanrao/RF/SVHN/results/{EXPERIMENT_NAME}',
        save_results_every = 1000,
        checkpoint_every = 10000,
        num_samples = 16,
        use_ema = True,
        resume_from = RESUME_PATH # Pass resume path here
    )

    print(f"Starting Stage 1: {EXPERIMENT_NAME}")
    trainer.forward()

if __name__ == "__main__":
    main()