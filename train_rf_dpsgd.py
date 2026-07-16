"""
DP-SGD training for Rectified Flow on CIFAR-10.

Key differences vs train_rf_gold_stand.py:
  - Opacus PrivacyEngine replaces Accelerate Trainer
  - Per-sample gradient clipping + Gaussian noise (done by DPOptimizer)
  - flash_attn=False  (fused CUDA kernels break per-sample grad hooks)
  - Single-GPU only   (Opacus DDP support is experimental; not used here)
  - EMA tracks dp_unet._module weights directly, outside the GradSampleModule
  - Privacy budget (ε, δ) reported every LOG_EVERY steps and saved to CSV
  - Checkpoints store accountant state so resuming gives correct total-ε
"""

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from rectified_flow_pytorch import RectifiedFlow, Unet
import torchvision
import torchvision.transforms as transforms
import os, csv, copy, random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torchvision.utils import save_image

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.utils.batch_memory_manager import BatchMemoryManager

# ── Configuration ─────────────────────────────────────────────────────────────
EXPERIMENT_NAME   = 'rf_dpsgd_eps1'
TOTAL_STEPS       = 200000
BATCH_SIZE        = 256        # Larger batch → lower sampling rate q → better ε/step
LR                = 3e-4
DATA_ROOT         = '/home/ethanrao/MIA_LDM/VAE2Diffusion/data'
SPLIT_FILE        = '/cranberry/ethanrao/RF/CIFAR10/CIFAR10_train_ratio0.5.npz'

CHECKPOINTS_DIR   = f'/cranberry/ethanrao/RF/CIFAR10/checkpoints/{EXPERIMENT_NAME}'
RESULTS_DIR       = f'/cranberry/ethanrao/RF/CIFAR10/results/{EXPERIMENT_NAME}'

RESUME_PATH       = None   # e.g. '.../checkpoint.100000.pt', or None to start fresh

# ── DP Hyperparameters ────────────────────────────────────────────────────────
# δ is set to 1/N automatically in main().
TARGET_EPSILON    = 1.0   # Privacy budget ε.  Lower = more private, worse utility.
                           # Common choices: 1 (strong), 3, 10 (relaxed).
MAX_GRAD_NORM     = 1.0    # Per-sample gradient clipping threshold C.

# ── Training Rhythm ───────────────────────────────────────────────────────────
LOG_EVERY         = 1000   # Steps between val loss + privacy report + CSV row
SAVE_EVERY        = 10000  # Steps between checkpoint saves
NUM_SAMPLES       = 16     # Images to generate at each LOG_EVERY checkpoint
EMA_DECAY         = 0.9999

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ──────────────────────────────────────────────────────────────────────────────


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DropLabelsDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        return img


# ── EMA helpers ───────────────────────────────────────────────────────────────

def build_ema_model(source_module):
    """Deep-copy of the raw Unet (not the GradSampleModule wrapper)."""
    return copy.deepcopy(source_module).eval().to(DEVICE)


@torch.no_grad()
def update_ema(ema_module, dp_unet, decay=EMA_DECAY):
    """Update EMA shadow weights from the underlying Unet inside dp_unet."""
    for ema_p, live_p in zip(ema_module.parameters(),
                              dp_unet._module.parameters()):
        ema_p.data.mul_(decay).add_(live_p.data, alpha=1.0 - decay)


# ── Sampling ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_samples(rf_model, dp_unet, ema_module, n, path):
    """Sample using EMA weights; temporarily swap rf_model.model."""
    rf_model.model = ema_module
    ema_module.eval()
    samples = rf_model.sample(batch_size=n)
    rf_model.model = dp_unet          # restore DP-wrapped model
    save_image(samples, path, nrow=4, normalize=True, value_range=(-1, 1))


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def calculate_val_loss(rf_model, val_loader):
    rf_model.eval()
    total, n = 0.0, 0
    for data in val_loader:
        data = data.to(DEVICE)
        total += rf_model(data).item()
        n += 1
    rf_model.train()
    return total / n if n else 0.0


# ── Checkpointing ─────────────────────────────────────────────────────────────

def save_checkpoint(step, dp_unet, ema_module, optimizer,
                    privacy_engine, delta, ckpt_dir):
    path = Path(ckpt_dir) / f'checkpoint.{step}.pt'
    epsilon = privacy_engine.get_epsilon(delta=delta)
    torch.save({
        'step':      step,
        'epsilon':   epsilon,
        'model':     dp_unet._module.state_dict(),
        'ema_model': ema_module.state_dict(),
        'optimizer': optimizer.state_dict(),
        'accountant': privacy_engine.accountant.state_dict(),
    }, path)
    print(f"[{step}] Saved checkpoint → {path}  (ε={epsilon:.3f})")


def load_checkpoint(path, raw_unet, ema_module, optimizer, privacy_engine):
    """
    Load before make_private: weights go into raw_unet directly.
    Returns the step number parsed from the filename.
    """
    path = Path(path)
    if not path.exists():
        print(f"!! Checkpoint not found at {path}, starting from scratch !!")
        return 0

    print(f"Loading checkpoint from {path}...")
    pkg = torch.load(path, map_location=DEVICE)

    raw_unet.load_state_dict(pkg['model'], strict=True)
    ema_module.load_state_dict(pkg['ema_model'])

    try:
        optimizer.load_state_dict(pkg['optimizer'])
    except Exception as e:
        print(f"  Warning: optimizer state not loaded ({e})")

    if 'accountant' in pkg:
        try:
            privacy_engine.accountant.load_state_dict(pkg['accountant'])
            print(f"  Privacy accountant state restored (previous ε={pkg.get('epsilon', '?'):.3f})")
        except Exception as e:
            print(f"  Warning: accountant state not loaded ({e})")

    import re
    m = re.search(r'(\d+)', path.stem)
    start_step = int(m.group(1)) if m else 0
    print(f"  Resuming from step {start_step}")
    return start_step


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    seed_everything(42)

    Path(CHECKPOINTS_DIR).mkdir(parents=True, exist_ok=True)
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, 'loss_log.csv')

    # ── Model ─────────────────────────────────────────────────────────────────
    # flash_attn=False: fused CUDA attention kernels prevent per-sample grad hooks
    # num_residual_streams=1: HyperConnections with s>1 rearranges (b*s)->( b,s)
    #   inside width_connection; Opacus vmap passes batch=1 per sample, so
    #   b*s=1 can't be split by s=2. Setting s=1 makes the division trivially 1÷1=1.
    raw_unet = Unet(
        dim=128,
        dim_mults=(1, 2, 2, 2),
        channels=3,
        flash_attn=False,
        dropout=0.1,
        num_residual_streams=1,
    )

    # Fix any DP-incompatible layers (e.g. BatchNorm → GroupNorm).
    # Unet typically uses GroupNorm already; this is a safety check.
    raw_unet = ModuleValidator.fix(raw_unet)
    errors = ModuleValidator.validate(raw_unet, strict=False)
    if errors:
        print(f"Model validation warnings (non-fatal): {errors}")

    rf_model = RectifiedFlow(raw_unet)

    # rf_model = RectifiedFlow(
    #     raw_unet,
    #     time_distribution='exponential',
    #     time_distribution_params={'alpha': 6.0},
    # )
    rf_model = rf_model.to(DEVICE)

    # ── Datasets ──────────────────────────────────────────────────────────────
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])
    full_train = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True, transform=transform)

    split = np.load(SPLIT_FILE)
    train_dataset = DropLabelsDataset(Subset(full_train, split['mia_train_idxs'].tolist()))
    val_dataset   = DropLabelsDataset(Subset(full_train, split['mia_eval_idxs'].tolist()))

    N = len(train_dataset)
    TARGET_DELTA = 1.0 / N    # Standard principled choice: δ = 1/N

    # Opacus will replace this loader's sampler with Poisson sampling internally
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # ── Optimizer + EMA (before make_private) ─────────────────────────────────
    optimizer = torch.optim.Adam(raw_unet.parameters(), lr=LR)
    ema_module = build_ema_model(raw_unet)

    # ── Privacy Engine ────────────────────────────────────────────────────────
    privacy_engine = PrivacyEngine(accountant='rdp')

    # Compute equivalent epochs for noise-multiplier search
    steps_per_epoch = N / BATCH_SIZE
    epochs = TOTAL_STEPS / steps_per_epoch

    # Load checkpoint BEFORE make_private (weights go into raw_unet directly)
    start_step = 0
    if RESUME_PATH:
        start_step = load_checkpoint(
            RESUME_PATH, raw_unet, ema_module, optimizer, privacy_engine)

    dp_unet, dp_optimizer, private_loader = privacy_engine.make_private_with_epsilon(
        module=raw_unet,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=TARGET_EPSILON,
        target_delta=TARGET_DELTA,
        max_grad_norm=MAX_GRAD_NORM,
        epochs=epochs,
    )

    # Point rf_model at the DP-wrapped unet so gradients flow through Opacus hooks
    rf_model.model = dp_unet

    noise_mult = dp_optimizer.noise_multiplier
    print(f"\n{'='*60}")
    print(f"DP-SGD Config:")
    print(f"  N={N},  δ={TARGET_DELTA:.2e},  target ε={TARGET_EPSILON}")
    print(f"  Noise multiplier σ={noise_mult:.4f},  C={MAX_GRAD_NORM}")
    print(f"  Batch size={BATCH_SIZE},  q={BATCH_SIZE/N:.5f}")
    print(f"  Equivalent epochs={epochs:.1f},  total steps={TOTAL_STEPS}")
    print(f"{'='*60}\n")

    # ── CSV header ────────────────────────────────────────────────────────────
    if not RESUME_PATH or not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(['step', 'train_loss', 'val_loss', 'epsilon'])

    # ── Training Loop ─────────────────────────────────────────────────────────
    rf_model.train()
    
    # Set max physical batch size to avoid OOM
    MAX_PHYSICAL_BATCH_SIZE = 64
    
    logical_step = start_step

    print(f"Training from logical step {start_step} to {TOTAL_STEPS} ...")

    with tqdm(total=TOTAL_STEPS, initial=start_step) as pbar:
        while logical_step < TOTAL_STEPS:
            # Wrap private_loader with BatchMemoryManager for each epoch iteration
            with BatchMemoryManager(
                data_loader=private_loader,
                max_physical_batch_size=MAX_PHYSICAL_BATCH_SIZE,
                optimizer=dp_optimizer
            ) as memory_safe_data_loader:
                
                for data in memory_safe_data_loader:
                    data = data.to(DEVICE)

                    # Forward + backward (Opacus handles gradients accumulation safely)
                    dp_optimizer.zero_grad()
                    loss = rf_model(data)
                    loss.backward()
                    dp_optimizer.step()

                    # Opacus sets this flag to False when logical batch is complete and a true step occurs
                    if not dp_optimizer._is_last_step_skipped:
                        logical_step += 1
                        pbar.update(1)

                        # EMA update (on underlying Unet, not the GradSampleModule)
                        update_ema(ema_module, dp_unet)

                        # ── Periodic logging ──────────────────────────────────
                        if logical_step % LOG_EVERY == 0:
                            val_loss = calculate_val_loss(rf_model, val_loader)
                            epsilon  = privacy_engine.get_epsilon(delta=TARGET_DELTA)

                            # Print statements use tqdm.write to avoid breaking the progress bar
                            tqdm.write(f"[{logical_step:>7}]  train={loss.item():.4f}  "
                                       f"val={val_loss:.4f}  ε={epsilon:.3f}  (δ={TARGET_DELTA:.2e})")

                            with open(csv_path, 'a', newline='') as f:
                                csv.writer(f).writerow(
                                    [logical_step, f'{loss.item():.6f}', f'{val_loss:.6f}', f'{epsilon:.4f}'])

                            img_path = os.path.join(RESULTS_DIR, f'samples.{logical_step}.png')
                            generate_samples(rf_model, dp_unet, ema_module, NUM_SAMPLES, img_path)

                        # ── Periodic checkpoint ───────────────────────────────
                        if logical_step % SAVE_EVERY == 0:
                            save_checkpoint(logical_step, dp_unet, ema_module,
                                            dp_optimizer, privacy_engine, TARGET_DELTA,
                                            CHECKPOINTS_DIR)

                        if logical_step >= TOTAL_STEPS:
                            break

    # Final checkpoint
    save_checkpoint(TOTAL_STEPS, dp_unet, ema_module,
                    dp_optimizer, privacy_engine, TARGET_DELTA,
                    CHECKPOINTS_DIR)

    final_eps = privacy_engine.get_epsilon(delta=TARGET_DELTA)
    print(f"\nTraining complete.")
    print(f"Final privacy guarantee: ε={final_eps:.4f}, δ={TARGET_DELTA:.2e}")


if __name__ == '__main__':
    main()