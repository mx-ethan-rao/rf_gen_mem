import torch
from rectified_flow_pytorch import RectifiedFlow, Unet, ReflowTrainer
import os
import glob

# --- Helper to Find Stage 1 Checkpoint ---
def find_latest_checkpoint(folder):
    search_path = os.path.join(folder, "checkpoint.*.pt")
    files = glob.glob(search_path)
    if not files:
        return None
    try:
        # Sort by step number
        return max(files, key=lambda f: int(f.split('.')[-2]))
    except ValueError:
        return max(files, key=os.path.getmtime)

def main():
    # --- Configuration ---
    # Paths
    ROOT_DIR = '/cranberry/ethanrao/RF/CIFAR10'
    STAGE1_CHECKPOINT_DIR = os.path.join(ROOT_DIR, 'checkpoints', 'rf_stage1_gs_member')
    
    # Output for Stage 2
    # Note: ReflowTrainer expects string paths, not Path objects
    OUTPUT_CHECKPOINTS = os.path.join(ROOT_DIR, 'checkpoints', 'reflow_lipis_stage2_gs_member')
    OUTPUT_RESULTS = os.path.join(ROOT_DIR, 'results', 'reflow_lipis_stage2_gs_member')
    
    # Hyperparameters
    TOTAL_STEPS = 20000        
    BATCH_SIZE = 128
    LR = 3e-4
    If_LIPISWITHHUBER = True
    
    # --- 1. Initialize Stage 1 (Teacher) Model ---
    print("Initializing Stage 1 Model (Teacher/Student Base)...")
    
    # CRITICAL: Must match Stage 1 architecture EXACTLY
    base_unet = Unet(
        dim = 128,
        dim_mults = (1, 2, 2, 2),
        channels = 3,
        flash_attn = True,
        dropout = 0.1
    )

    # Initialize Base Rectified Flow
    # We pass this to the trainer. The trainer will clone it to create the frozen teacher.
    if If_LIPISWITHHUBER:
        base_rf = RectifiedFlow(
            base_unet, 
            data_shape=(3, 32, 32),
            loss_fn = 'pseudo_huber_with_lpips',
            loss_fn_kwargs = dict(
                lpips_kwargs = dict(vgg_weights = 'DEFAULT')
            )
        )
    else:
        base_rf = RectifiedFlow(base_unet, data_shape=(3, 32, 32))

    # --- 2. Load Stage 1 Weights ---
    print(f"Searching for checkpoints in {STAGE1_CHECKPOINT_DIR}...")
    checkpoint_path = find_latest_checkpoint(STAGE1_CHECKPOINT_DIR)
    
    if checkpoint_path is None:
        raise FileNotFoundError(f"Could not find any Stage 1 checkpoints in {STAGE1_CHECKPOINT_DIR}")

    print(f"Loading Teacher Weights from: {checkpoint_path}")
    pkg = torch.load(checkpoint_path, map_location='cpu')

    # Load EMA weights if available (Best practice: Distill from the best version of teacher)
    if 'ema_model' in pkg and pkg['ema_model'] is not None:
        print(">> Loading EMA weights")
        state_dict = pkg['ema_model']
        # Fix prefix issues if they exist
        clean_state_dict = {k.replace('ema_model.', ''): v for k, v in state_dict.items() if k.startswith('ema_model.')}
        if not clean_state_dict: 
            clean_state_dict = state_dict
        base_rf.load_state_dict(clean_state_dict)
    else:
        print(">> Loading Standard weights")
        base_rf.load_state_dict(pkg['model'])

    # --- 3. Initialize ReflowTrainer ---
    print("Initializing ReflowTrainer...")
    
    # The Trainer will:
    # 1. Wrap base_rf in Reflow()
    # 2. Deepcopy base_rf to create the frozen teacher
    # 3. Manage the synthetic data loop
    trainer = ReflowTrainer(
        rectified_flow = base_rf,
        num_train_steps = TOTAL_STEPS,
        learning_rate = LR,
        batch_size = BATCH_SIZE,
        checkpoints_folder = OUTPUT_CHECKPOINTS,
        results_folder = OUTPUT_RESULTS,
        save_results_every = 500,
        checkpoint_every = 500,
        num_samples = 16,
        # Optional: You can pass extra kwargs for optimizer/EMA if needed
        # adam_kwargs = dict(betas=(0.9, 0.99)),
    )

    # --- 4. Start Training ---
    print(f"Starting Stage 2 Reflow Training...")
    print(f"Logs will be saved to: {OUTPUT_RESULTS}")
    
    # ReflowTrainer.forward() runs the entire loop
    trainer.forward()

if __name__ == "__main__":
    main()