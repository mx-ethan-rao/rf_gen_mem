"""
Latent Rectified Flow on MS-COCO
- Encoder: stabilityai/sd-vae-ft-mse (frozen), 512x512 → 4×64×64 latents
- Flow model: Unet trained in latent space with RF flow-matching loss
- Multi-GPU via Accelerate
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.utils import make_grid, save_image
import os
import csv
from datasets import load_from_disk
from diffusers import AutoencoderKL
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration

from rectified_flow_pytorch import RectifiedFlow, Unet

# ── Config ────────────────────────────────────────────────────────────────────
DATA_ROOT       = '/data/mingxing/tmp/MSCOCO/coco2017_val_splits'
EXPERIMENT_NAME = 'latent_rf_mscoco'
CKPT_DIR        = f'/cranberry/ethanrao/RF/MSCOCO/checkpoints/{EXPERIMENT_NAME}'
RESULTS_DIR     = f'/cranberry/ethanrao/RF/MSCOCO/results/{EXPERIMENT_NAME}'
VAE_REPO        = 'stabilityai/sd-vae-ft-mse'
VAE_SCALE       = 0.18215
RESUME_PATH     = None   # e.g. '/path/to/checkpoint.50000.pt'

IMG_SIZE        = 512
LATENT_H        = IMG_SIZE // 8   # 64
LATENT_W        = IMG_SIZE // 8   # 64
LATENT_C        = 4

TOTAL_STEPS     = 150000
BATCH_SIZE      = 32      # reduce if OOM; 512×512 + VAE is memory-heavy
LR              = 1e-4
MAX_GRAD_NORM   = 1.0
SAVE_EVERY      = 5000
SAMPLE_EVERY    = 2000
LOG_EVERY       = 100
NUM_SAMPLES     = 16
EULER_STEPS     = 50      # integration steps for visualisation samples
SEED            = 42

# ── Transforms ────────────────────────────────────────────────────────────────
_train_tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])

def preprocess_train(examples):
    examples['pixel_values'] = [_train_tf(img.convert('RGB')) for img in examples['image']]
    return examples


class HFImageOnlyDataset(Dataset):
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]['pixel_values']


def collate_fn(examples):
    return torch.stack(examples).float()


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


# ── Euler sampling (for visualisation only) ───────────────────────────────────
@torch.no_grad()
def sample_images(unet, vae, device, n=16, steps=50):
    """Euler-integrate from noise→data in latent space, then decode."""
    unet.eval()
    z = torch.randn(n, LATENT_C, LATENT_H, LATENT_W, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=device)
        v = unet(z, times=t)
        z = z + v * dt
    imgs = vae.decode(z / VAE_SCALE).sample.clamp(-1.0, 1.0)
    unet.train()
    return imgs


def save_grid(tensor, path, nrow=4):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    grid = make_grid(tensor, nrow=nrow, normalize=True, value_range=(-1, 1))
    save_image(grid, path)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    set_seed(SEED)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    proj = ProjectConfiguration(project_dir=RESULTS_DIR)
    accelerator = Accelerator(project_config=proj)
    device   = accelerator.device
    is_main  = accelerator.is_main_process

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32  = True

    # ── Frozen VAE ────────────────────────────────────────────────────────────
    vae = AutoencoderKL.from_pretrained(VAE_REPO)
    vae.eval().requires_grad_(False)
    vae = vae.to(device)

    if is_main:
        with torch.no_grad():
            dummy  = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
            z_test = vae.encode(dummy).latent_dist.mean * VAE_SCALE
            assert z_test.shape[1:] == (LATENT_C, LATENT_H, LATENT_W), \
                f"Unexpected latent shape: {z_test.shape[1:]}"
            print(f"[VAE] latent shape: {z_test.shape[1:]}", flush=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    ds        = load_from_disk(DATA_ROOT)
    train_hf  = ds['train'].with_transform(preprocess_train)

    train_dataset = HFImageOnlyDataset(train_hf)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True, drop_last=True,
    )

    if is_main:
        print(f"Train size: {len(train_dataset)}", flush=True)

    # ── Flow model ────────────────────────────────────────────────────────────
    # Unet operates on (B, 4, 64, 64) latents.
    # dim_mults=(1,2,4,8) → downsample factor 8; 64%8==0 ✓
    unet = Unet(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        channels=LATENT_C,
        flash_attn=True,
        dropout=0.1,
    )
    # data_normalize_fn=None → identity (latents ≈ N(0,1), no extra scaling)
    rf_model = RectifiedFlow(
        unet,
        data_normalize_fn=None,
        data_unnormalize_fn=None,
        # time_distribution='exponential',
        # time_distribution_params={'alpha': 4.0},
    )

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(rf_model.parameters(), lr=LR, betas=(0.9, 0.999))

    # ── Resume ────────────────────────────────────────────────────────────────
    start_step = 0
    if RESUME_PATH and os.path.exists(RESUME_PATH):
        ckpt = torch.load(RESUME_PATH, map_location='cpu')
        rf_model.load_state_dict(ckpt['model'], strict=True)
        start_step = ckpt.get('step', 0)
        if is_main:
            print(f"[Resume] step {start_step} from {RESUME_PATH}", flush=True)

    # ── Accelerate prepare ────────────────────────────────────────────────────
    rf_model, optimizer, train_loader = accelerator.prepare(
        rf_model, optimizer, train_loader
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, 'loss_log.csv')
    if is_main:
        # Only write header if starting fresh (not resuming into existing log)
        write_header = not (RESUME_PATH and os.path.exists(csv_path))
        if write_header:
            with open(csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(['step', 'loss'])

    # ── Training ──────────────────────────────────────────────────────────────
    dl = cycle(train_loader)
    if is_main:
        print(f"Starting: {EXPERIMENT_NAME}  steps {start_step}→{TOTAL_STEPS}", flush=True)

    for step in range(start_step, TOTAL_STEPS):
        rf_model.train()
        images = next(dl).to(device)  # (B, 3, 512, 512) in [-1, 1]

        # Encode to latents; no gradient through VAE
        with torch.no_grad():
            z = vae.encode(images).latent_dist.mean * VAE_SCALE  # (B, 4, 64, 64)

        # RF flow-matching loss in latent space
        loss = rf_model(z)

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(rf_model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        optimizer.zero_grad()

        if is_main:
            current_step = step + 1

            if current_step % LOG_EVERY == 0:
                accelerator.print(f'[{current_step}/{TOTAL_STEPS}] loss: {loss.item():.4f}')
                with open(csv_path, 'a', newline='') as f:
                    csv.writer(f).writerow([current_step, f'{loss.item():.6f}'])

            if current_step % SAMPLE_EVERY == 0:
                unwrapped = accelerator.unwrap_model(rf_model)
                samples = sample_images(unwrapped.model, vae, device, n=NUM_SAMPLES, steps=EULER_STEPS)
                save_grid(
                    samples.cpu(),
                    os.path.join(RESULTS_DIR, f'samples_{current_step:06d}.png'),
                )

            if current_step % SAVE_EVERY == 0:
                unwrapped = accelerator.unwrap_model(rf_model)
                torch.save(
                    {'model': unwrapped.state_dict(), 'step': current_step},
                    os.path.join(CKPT_DIR, f'checkpoint.{current_step}.pt'),
                )

        accelerator.wait_for_everyone()

    if is_main:
        print('Training complete.', flush=True)


if __name__ == '__main__':
    main()
