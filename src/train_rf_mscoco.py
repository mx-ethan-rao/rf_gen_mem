import torch
from torch.utils.data import Dataset, DataLoader
from rectified_flow_pytorch import RectifiedFlow, Unet, Trainer
from rectified_flow_pytorch.rectified_flow import cycle, divisible_by, exists
import torchvision.transforms as transforms
import os
import csv
from pathlib import Path
import re
from datasets import load_from_disk

# --- Transform for 128x128 COCO images ---
_transform = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])

def preprocess_train(examples):
    images = [img.convert('RGB') for img in examples['image']]
    examples['pixel_values'] = [_transform(img) for img in images]
    return examples

def collate_fn(examples):
    pixel_values = torch.stack([example['pixel_values'] for example in examples])
    return pixel_values.to(memory_format=torch.contiguous_format).float()

def load_coco_datasets():
    ds = load_from_disk('/data/mingxing/tmp/MSCOCO/coco2017_val_splits')
    train_dataset = ds['train'].with_transform(preprocess_train)
    test_dataset = ds['test'].with_transform(preprocess_train)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, shuffle=False, batch_size=32, collate_fn=collate_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, shuffle=False, batch_size=32, collate_fn=collate_fn)
    return train_dataset, test_dataset, train_dataloader, test_dataloader

# --- Wrapper to extract only image tensors from HF dataset ---
class HFImageOnlyDataset(Dataset):
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]['pixel_values']

# --- Subclassed Trainer to add CSV Logging, Validation, and Resume ---
class LoggedTrainer(Trainer):
    def __init__(self, *args, val_dataset=None, resume_from=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(val_dataset, batch_size=kwargs.get('batch_size', 32), shuffle=False)

        self.start_step = 0

        if resume_from:
            self.load_checkpoint(resume_from)

        if self.is_main:
            self.csv_path = os.path.join(self.results_folder, 'loss_log.csv')
            if not resume_from or not os.path.exists(self.csv_path):
                with open(self.csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['step', 'train_loss', 'val_loss'])

    def load_checkpoint(self, path):
        path = Path(path)
        if not path.exists():
            path = self.checkpoints_folder / path

        if not path.exists():
            print(f"!! Checkpoint not found at {path}, starting from scratch !!")
            return

        print(f"Loading checkpoint from {path}...")

        load_package = torch.load(path, map_location=self.accelerator.device)

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(load_package["model"], strict=True)

        if self.is_main and exists(self.ema_model) and "ema_model" in load_package:
            if load_package["ema_model"] is not None:
                self.ema_model.load_state_dict(load_package["ema_model"])

        try:
            self.optimizer.load_state_dict(load_package["optimizer"])
        except Exception as e:
            print(f"Warning: Failed to load optimizer state: {e}")

        try:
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

        print(f"Training starting/resuming from step {self.start_step} to {self.num_train_steps}")

        for ind in range(self.start_step, self.num_train_steps):
            step = ind + 1
            self.model.train()
            data = next(dl)

            if self.return_loss_breakdown:
                loss, loss_breakdown = self.model(data, return_loss_breakdown=True)
                self.log(loss_breakdown._asdict(), step=step)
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

                    sampled = self.sample(fname=str(self.results_folder / f'results.{step}.png'))
                    self.log_images(sampled, step=step)

                if divisible_by(step, self.checkpoint_every):
                    self.save(f'checkpoint.{step}.pt')

            self.accelerator.wait_for_everyone()

def main():
    # --- Configuration ---
    EXPERIMENT_NAME = 'rf_stage1_exp_alpha4'
    TOTAL_STEPS = 150000
    BATCH_SIZE = 32
    LR = 1e-4
    TIME_DISTRIBUTION = 'exponential'  # Options: 'uniform', 'exponential'
    TIME_DISTRIBUTION_PARAMS = {'alpha': 4.0}

    # --- Resume Config ---
    RESUME_PATH = None

    # --- 1. Define Model (sized for 128x128) ---
    model = Unet(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        channels=3,
        flash_attn=True,
        dropout=0.1,
    )
    if TIME_DISTRIBUTION == 'uniform':
        rf_model = RectifiedFlow(model, data_normalize_fn=None)
    else:
        rf_model = RectifiedFlow(model, data_normalize_fn=None, time_distribution=TIME_DISTRIBUTION, time_distribution_params=TIME_DISTRIBUTION_PARAMS)

    # --- 2. Load Datasets ---
    train_hf, test_hf, _, _ = load_coco_datasets()
    train_dataset = HFImageOnlyDataset(train_hf)
    val_dataset = HFImageOnlyDataset(test_hf)

    # --- 3. Initialize Trainer ---
    trainer = LoggedTrainer(
        rectified_flow=rf_model,
        dataset=train_dataset,
        val_dataset=val_dataset,
        num_train_steps=TOTAL_STEPS,
        batch_size=BATCH_SIZE,
        learning_rate=LR,
        checkpoints_folder=f'/cranberry/ethanrao/RF/MSCOCO/checkpoints/{EXPERIMENT_NAME}',
        results_folder=f'/cranberry/ethanrao/RF/MSCOCO/results/{EXPERIMENT_NAME}',
        save_results_every=1000,
        checkpoint_every=5000,
        num_samples=16,
        use_ema=True,
        resume_from=RESUME_PATH,
    )

    print(f"Starting: {EXPERIMENT_NAME}")
    trainer.forward()

if __name__ == "__main__":
    main()
