from copy import deepcopy
from pathlib import Path
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.nn.utils import spectral_norm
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

# --- 1. Discriminator (Spectral Norm + Initialization) ---
class Discriminator(nn.Module):
    def __init__(self, channels=3, dim=64):
        super().__init__()
        
        def block(in_c, out_c, normalize=True):
            # Spectral Norm constrains the Lipschitz constant, stabilizing GAN training
            layers = [spectral_norm(nn.Conv2d(in_c, out_c, 4, stride=2, padding=1))]
            if normalize:
                layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(channels, dim, normalize=True),   # 32 -> 16
            *block(dim, dim * 2),                    # 16 -> 8
            *block(dim * 2, dim * 4),                # 8 -> 4
            nn.Conv2d(dim * 4, 1, 4, stride=1, padding=0) # 4 -> 1
        )
        
        # Initialize weights to prevent "dead" starting state
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)

# --- 2. Reflow GAN Wrapper ---
class ReflowGAN(nn.Module):
    def __init__(
        self,
        rectified_flow,
        discriminator,
        frozen_model=None,
        batch_size=16,
        lambda_gan=0.1, 
    ):
        super().__init__()
        self.model = rectified_flow
        self.discriminator = discriminator
        self.data_shape = rectified_flow.data_shape
        self.batch_size = batch_size
        self.lambda_gan = lambda_gan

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

    def forward(self, real_data):
        # A. Distillation Loss (Reflow)
        noise = torch.randn((self.batch_size, *self.data_shape), device=self.device)
        
        # Teacher generates high-quality targets (50 steps)
        # Using more steps ensures the distillation target is high quality
        with torch.no_grad():
            teacher_img = self.frozen_model.sample(noise=noise, steps=50)
        
        # Student learns trajectory (MSE Loss)
        # The coupling is (noise, teacher_img). The model learns v = z1 - z0.
        reflow_loss = self.model(teacher_img, noise=noise)

        # B. Adversarial Loss (Generator Part)
        # Student One-Step Generation
        times = torch.zeros((self.batch_size,), device=self.device)
        
        # Get Student's velocity prediction at t=0
        _, pred_flow = self.model.predict_flow(self.model.model, noise, times=times)
        
        # Euler Integration: X1 = X0 + v * 1
        fake_images_onestep = noise + pred_flow
        
        # Generator wants D to classify fakes as Real (positive outputs)
        # Hinge Loss for G: -D(G(z))
        d_fake = self.discriminator(fake_images_onestep)
        gan_loss = -torch.mean(d_fake)

        total_loss = reflow_loss + (self.lambda_gan * gan_loss)
        
        return total_loss, reflow_loss, gan_loss, fake_images_onestep

# --- 3. Trainer (Robust Implementation) ---
class ReflowGANTrainer(nn.Module):
    def __init__(
        self,
        rectified_flow,
        dataset,
        num_train_steps=70000,
        batch_size=64,
        lr_g=2e-4,       
        lr_d=1e-4,       # Equal LR for stability prevents D from getting too strong too fast
        lambda_gan=0.1,  
        lambda_r1=0.1,   # Reduced from 10.0 to 0.1 for better stability on small images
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
        
        # Models
        discriminator = Discriminator(channels=rectified_flow.data_shape[0])
        self.model_wrapper = ReflowGAN(
            rectified_flow, 
            discriminator, 
            batch_size=batch_size, 
            lambda_gan=lambda_gan
        )

        # EMA for Student (Generator)
        if self.is_main:
            self.ema_model = EMA(
                self.model_wrapper.model, 
                forward_method_names=('sample',), 
                **ema_kwargs
            )
            self.ema_model.to(self.accelerator.device)

        # Optimizers (Separate G & D)
        self.opt_g = Adam(self.model_wrapper.model.parameters(), lr=lr_g, betas=(0.5, 0.9))
        self.opt_d = Adam(self.model_wrapper.discriminator.parameters(), lr=lr_d, betas=(0.5, 0.9))

        # Dataset
        self.dl = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
        
        # Prepare
        (self.model_wrapper, self.opt_g, self.opt_d, self.dl) = self.accelerator.prepare(
            self.model_wrapper, self.opt_g, self.opt_d, self.dl
        )

        self.steps = num_train_steps
        self.lambda_r1 = lambda_r1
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
        data = {
            'model': self.accelerator.unwrap_model(self.model_wrapper).model.state_dict(),
            'discriminator': self.accelerator.unwrap_model(self.model_wrapper).discriminator.state_dict(),
            'ema_model': self.ema_model.state_dict()
        }
        torch.save(data, str(self.checkpoints_folder / f'checkpoint_{step}.pt'))

    def forward(self):
        dl_iter = cycle(self.dl)
        
        for step in range(1, self.steps + 1):
            
            # --- 1. Train Discriminator ---
            self.model_wrapper.model.eval()
            self.model_wrapper.discriminator.train()
            self.opt_d.zero_grad()
            
            # Retrieve Data
            real_img = next(dl_iter)
            
            # Preprocessing (Normalization)
            # IMPORTANT: Normalization must happen BEFORE gradients are tracked for R1
            real_img = self.model_wrapper.model.data_normalize_fn(real_img)
            
            # CRITICAL FIX: Enable gradients HERE, on the final tensor entering D
            # This ensures R1 is calculated on the input to the network, not the raw data
            real_img.requires_grad_(True)
            
            # D Forward (Real)
            d_real = self.model_wrapper.discriminator(real_img)
            
            # D Forward (Fake) - Detached
            with torch.no_grad():
                noise = torch.randn_like(real_img)
                times = torch.zeros(real_img.size(0), device=self.accelerator.device)
                _, flow = self.model_wrapper.model.predict_flow(self.model_wrapper.model.model, noise, times=times)
                fake_img = noise + flow
            
            # Detach fake images so we don't backprop into Generator here
            d_fake = self.model_wrapper.discriminator(fake_img.detach())

            # Hinge Loss
            loss_d = (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
            
            # R1 Gradient Penalty Calculation
            # We calculate gradients of d_real outputs w.r.t. the real_img input
            grad_real = torch.autograd.grad(
                outputs=d_real.sum(), 
                inputs=real_img, 
                create_graph=True
            )[0]
            
            # Flatten gradients to compute norm
            r1_loss = grad_real.pow(2).view(grad_real.shape[0], -1).sum(1).mean()
            
            total_d_loss = loss_d + (0.5 * self.lambda_r1 * r1_loss)
            
            self.accelerator.backward(total_d_loss)
            
            # CRITICAL FIX: Gradient Clipping for Discriminator
            # This prevents the Step 70 "explosion" where weights become NaN/Inf or saturated
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model_wrapper.discriminator.parameters(), 1.0)
                
            self.opt_d.step()

            # --- 2. Train Generator ---
            self.model_wrapper.model.train()
            self.model_wrapper.discriminator.eval()
            self.opt_g.zero_grad()

            # G Forward (Reflow + Adv)
            # We pass real_img just to satisfy function signature if needed
            loss_g, loss_reflow, loss_adv, _ = self.model_wrapper(real_img)
            
            self.accelerator.backward(loss_g)
            
            # Gradient Clipping for Generator
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model_wrapper.model.parameters(), 1.0)
                
            self.opt_g.step()

            # --- 3. Logging & Saving ---
            if self.is_main:
                self.ema_model.update()
                
                # Log to console
                print(f"Step {step}: G={loss_g.item():.4f} (Reflow={loss_reflow.item():.4f}, Adv={loss_adv.item():.4f}), D={loss_d.item():.4f}, R1={r1_loss.item():.6f}")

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

        print("Reflow GAN Training Complete.")