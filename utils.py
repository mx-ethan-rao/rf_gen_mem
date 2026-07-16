import torch


# -----------------------------------------------------------------------------
# Solver Implementations
# -----------------------------------------------------------------------------

def get_velocity(model, x, t_scalar, device='cuda'):
    """Helper to get velocity from model with correct time scaling."""
    # NOTE: The rectified-flow-pytorch library uses continuous time [0, 1].
    t_tensor = torch.ones(x.shape[0], device=device) * t_scalar
    return model(x, times=t_tensor)

def ode_step_euler(model, x, t_scalar, dt, device='cuda'):
    """
    Standard First-Order Euler Step.
    x_{t+dt} = x_t + v(x_t, t) * dt
    """
    v = get_velocity(model, x, t_scalar, device)
    x_next = x + v * dt
    return x_next

def ode_step_rf_solver(model, x, t_scalar, dt, device='cuda'):
    """
    RF-Solver (Second-Order Taylor Expansion).
    Formula: x_{next} = x + v*dt + 0.5 * (dv/dt) * dt^2
    """
    # 1. Calculate current velocity v1
    v1 = get_velocity(model, x, t_scalar, device)
    
    # 2. Finite Difference Perturbation
    epsilon = dt 
    
    # Lookahead point
    x_pert = x + v1 * epsilon
    t_pert = t_scalar + epsilon
    
    # Clamp t_pert to [0, 1] to avoid out-of-distribution queries
    t_pert = max(0.0, min(1.0, t_pert))
    
    # 3. Calculate velocity at perturbed point v2
    v2 = get_velocity(model, x_pert, t_pert, device)
    
    # 4. Estimate derivative (dv/dt)
    if abs(epsilon) < 1e-6:
        dv_dt = 0
    else:
        dv_dt = (v2 - v1) / epsilon
        
    # 5. Taylor Update
    x_next = x + v1 * dt + 0.5 * dv_dt * (dt**2)
    
    return x_next

def solve_ode(model, x_start, steps, direction='forward', solver='euler', device='cuda'):
    """
    Unified ODE solver for both forward (Generation) and backward (Inversion).
    direction: 'inverse' (1 -> 0) or 'forward' (0 -> 1)
    """
    dt = 1.0 / steps
    
    if direction == 'inverse':
        dt = -dt # Moving backwards (1.0 -> 0.0)
    
    # Define range based on steps
    time_range = range(steps)
    
    x = x_start.clone()
    print(f"   > Running {solver.upper()} solver ({direction}, {steps} steps)...")

    with torch.no_grad():
        for i in time_range:
            # Calculate current time scalar t
            if direction == 'inverse':
                # Inverse: Start at 1.0, go down
                t_curr = 1.0 + (i * dt) 
            else:
                # Forward: Start at 0.0, go up
                t_curr = 0.0 + (i * dt)
                
            # Clamp t_curr to [0, 1] to be safe
            t_curr = max(0.0, min(1.0, t_curr))
            
            if solver == 'rf_solver':
                x = ode_step_rf_solver(model, x, t_curr, dt, device)
            else:
                x = ode_step_euler(model, x, t_curr, dt, device)
            
    return x
