import torch
from torch.utils.data import Dataset, DataLoader
from rectified_flow_pytorch import RectifiedFlow, Unet, Trainer
from rectified_flow_pytorch.rectified_flow import cycle, divisible_by
import torchvision
import torchvision.transforms as transforms
import os
import csv

# --- Essential Wrapper to Strip Labels ---
class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img

# --- Subclassed Trainer to add CSV Logging and Validation ---
class LoggedTrainer(Trainer):
    def __init__(self, *args, val_dataset=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.val_loader = None
        if val_dataset:
            # val_loader doesn't need to be prepared by accelerator 
            # if we move batches to device manually in calculate_val_loss
            self.val_loader = DataLoader(val_dataset, batch_size=kwargs.get('batch_size', 128), shuffle=False)
        
        if self.is_main:
            self.csv_path = os.path.join(self.results_folder, 'loss_log.csv')
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['step', 'train_loss', 'val_loss'])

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

        for ind in range(self.num_train_steps):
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
    EXPERIMENT_NAME = 'rf_stage1_exp_alpha6'  # Unique name for this experiment
    TOTAL_STEPS = 200000        
    BATCH_SIZE = 128
    LR = 1e-4
    DATA_ROOT = '/cranberry/ethanrao/RF/IMNT64/data1'
    TIME_DISTRIBUTION = 'exponential'  # Options: 'uniform', 'exponential'
    TIME_DISTRIBUTION_PARAMS = {'alpha': 4.0}
    
    # --- 1. Define Model ---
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
    if TIME_DISTRIBUTION == 'uniform':
        rf_model = RectifiedFlow(model, data_normalize_fn=None)
    else:
        rf_model = RectifiedFlow(model, data_normalize_fn=None, time_distribution=TIME_DISTRIBUTION, time_distribution_params=TIME_DISTRIBUTION_PARAMS)


    # --- 2. Define Datasets ---
    transform = transforms.Compose([
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),  
    ])
    
    # Standard Training Set (50k images)
    train_raw = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "train"), transform=transform)
    # Standard Test Set (10k images) - used here as Validation
    val_raw = torchvision.datasets.ImageFolder(root=os.path.join(DATA_ROOT, "val"), transform=transform)

    
    train_dataset = DropLabelsDataset(train_raw)
    val_dataset = DropLabelsDataset(val_raw)

    # --- 3. Initialize Trainer ---
    trainer = LoggedTrainer(
        rectified_flow = rf_model,
        dataset = train_dataset,
        val_dataset = val_dataset,
        num_train_steps = TOTAL_STEPS,
        batch_size = BATCH_SIZE,
        learning_rate = LR,
        checkpoints_folder = f'/cranberry/ethanrao/RF/IMNT64_centered/checkpoints/{EXPERIMENT_NAME}',
        results_folder = f'/cranberry/ethanrao/RF/IMNT64_centered/results/{EXPERIMENT_NAME}',
        save_results_every = 1000,
        checkpoint_every = 5000,
        num_samples = 16,
        use_ema = True
    )

    print(f"Starting Stage 1: {EXPERIMENT_NAME}")
    trainer.forward()

if __name__ == "__main__":
    main()