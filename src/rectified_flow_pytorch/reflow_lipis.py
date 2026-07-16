from copy import deepcopy
from pathlib import Path
import math
import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision.utils import save_image
from einops import rearrange
from accelerate import Accelerator
from ema_pytorch import EMA

# --- Helpers ---

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

# --- 1. Reflow LPIPS Wrapper ---
class ReflowLPIPS(nn.Module):
    def __init__(
        self,
        rectified_flow,
        frozen_model=None,
        batch_size=16,
    ):
        super().__init__()
        self.model = rectified_flow
        self.data_shape = rectified_flow.data_shape
        self.batch_size = batch_size

        # Deepcopy Teacher (Frozen) to generate targets
        if frozen_model is None:
            frozen_model = deepcopy(rectified_flow)
            for p in frozen_model.parameters():
                p.detach_()
        self.frozen_model = frozen_model

    @property
    def device(self):
        return next(self.model.parameters()).device

    def parameters(self):
        return self.model.parameters()

    def forward(self):
        # 1. Generate Noise
        noise = torch.randn((self.batch_size, *self.data_shape), device=self.device)
        
        # 2. Teacher generates high-quality targets (Synthetic Data)
        # Using 50 steps for high quality targets
        with torch.no_grad():
            teacher_img = self.frozen_model.sample(noise=noise, steps=50)
        
        # 3. Student learns from Teacher
        # The loss function (PseudoHuberLossWithLPIPS) is handled inside rectified_flow.py
        # We pass 'teacher_img' as the target (data). 
        # The student (self.model) tries to map noise -> teacher_img.
        loss = self.model(teacher_img, noise=noise)
        
        return loss

# --- 2. Trainer ---
class ReflowLPIPSTrainer(nn.Module):
    def __init__(
        self,
        rectified_flow,
        dataset, # Kept for API consistency, though LPIPS reflow is self-supervised
        num_train_steps=70000,
        batch_size=64,
        learning_rate=2e-4,       
        checkpoints_folder='./checkpoints',
        results_folder='./results',
        checkpoint_every=2000,
        save_results_every=500,
        num_samples=16,
        accelerate_kwargs={},
        ema_kwargs={}
    ):
        super().__init__()
        self.accelerator = Accelerator(**accelerate_kwargs)
        
        # Wrapper
        self.model_wrapper = ReflowLPIPS(
            rectified_flow, 
            batch_size=batch_size
        )

        # EMA
        if self.is_main:
            self.ema_model = EMA(
                self.model_wrapper.model, 
                forward_method_names=('sample',), 
                **ema_kwargs
            )
            self.ema_model.to(self.accelerator.device)

        # Optimizer
        self.opt = Adam(self.model_wrapper.model.parameters(), lr=learning_rate, betas=(0.5, 0.9))

        # Dataset / Dataloader
        # Although Reflow is self-supervised (noise->teacher), we keep the dataloader 
        # structure if you want to extend it later or for consistency.
        self.dl = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
        
        # Prepare
        (self.model_wrapper, self.opt, self.dl) = self.accelerator.prepare(
            self.model_wrapper, self.opt, self.dl
        )

        self.steps = num_train_steps
        self.checkpoints_folder = Path(checkpoints_folder)
        self.results_folder = Path(results_folder)
        self.checkpoint_every = checkpoint_every
        self.save_results_every = save_results_every
        self.num_samples = num_samples
        
        for p in [self.checkpoints_folder, self.results_folder]:
            p.mkdir(exist_ok=True, parents=True)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def save(self, step):
        if not self.is_main: return
        # mimicing the saving style of reflow_gan.py: save the student model directly
        data = {
            'model': self.accelerator.unwrap_model(self.model_wrapper).model.state_dict(),
            'ema_model': self.ema_model.state_dict(),
            'optimizer': self.opt.state_dict() # Optional
        }
        torch.save(data, str(self.checkpoints_folder / f'checkpoint_{step}.pt'))

    def forward(self):
        # dl_iter = cycle(self.dl) # Not needed for pure synthetic reflow
        
        for step in range(1, self.steps + 1):
            
            self.model_wrapper.train()
            self.opt.zero_grad()

            # Forward pass (Self-supervised: Noise -> Teacher)
            loss = self.model_wrapper()
            
            self.accelerator.backward(loss)
            
            # Gradient Clipping (Good practice for LPIPS too)
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model_wrapper.model.parameters(), 1.0)
                
            self.opt.step()

            # --- Logging & Saving ---
            if self.is_main:
                self.ema_model.update()
                
                print(f"Step {step}: Loss={loss.item():.4f}")

                if step % self.save_results_every == 0:
                    self.ema_model.ema_model.eval()
                    with torch.no_grad():
                        sample_noise = torch.randn(self.num_samples, *self.model_wrapper.data_shape, device=self.accelerator.device)
                        times = torch.zeros(self.num_samples, device=self.accelerator.device)
                        _, flow_s = self.ema_model.ema_model.predict_flow(self.ema_model.ema_model.model, sample_noise, times=times)
                        sampled = sample_noise + flow_s
                        
                    sampled = self.model_wrapper.model.data_unnormalize_fn(sampled)
                    sampled.clamp_(0., 1.)
                    save_image(sampled, str(self.results_folder / f'{step}.png'), nrow=int(math.sqrt(self.num_samples)))

                if step % self.checkpoint_every == 0:
                    self.save(step)

        print("Reflow LPIPS Training Complete.")