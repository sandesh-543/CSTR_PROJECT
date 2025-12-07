# cstr_env.py (PHYSICS FIXED)
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.integrate import solve_ivp

# # --- HARDCODED PHYSICS ---
# rho = 0.9342; Cp = 3.01; kw = 4032.0; Ar = 0.215; Vr = 10.0
# mk = 5.0; Cpk = 2.0; Vk = 10.0
# k10 = 1.287e12; k20 = 1.287e12; k30 = 9.043e9
# EA1_R = 9758.3; EA2_R = 9758.3; EA3_R = 8560.0
# dH1 = 4.2; dH2 = -11.0; dH3 = -41.85

# HOT START INPUTS
Tin_default  = 380.0 
Tkin_default = 380.0 
CAin_default = 5.1
CBin_default = 0.0

class CstrEnv(gym.Env):
    def __init__(self):
        super(CstrEnv, self).__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # Expanded observation space for safety
        low_obs  = np.array([0.0, 0.0, 200.0, 200.0], dtype=np.float32)
        high_obs = np.array([20.0, 20.0, 600.0, 600.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low_obs, high=high_obs, dtype=np.float32)
        
        self.dt = 30.0 / 3600.0 
        self.max_steps = 200 
        self.setpoint_CB = 1.0 

    def reset(self, seed=None):
        super().reset(seed=seed)
        # Start at 380K
        self.state = np.array([5.1, 0.0, 380.0, 380.0], dtype=np.float32)
        self.steps = 0
        return self.state, {}

    def step(self, action):
        Fin  = 350.0 + (float(action[0]) * 350.0)
        Fkin = 200.0 + (float(action[1]) * 200.0)

        def vdv_ode_python(t, x):
            CA, CB, Tr, Tk = x
            
            k1 = k10 * np.exp(-EA1_R / Tr)
            k2 = k20 * np.exp(-EA2_R / Tr)
            k3 = k30 * np.exp(-EA3_R / Tr)
            
            dCAdt = (Fin/Vr)*(CAin_default - CA) - k1*CA - k3*(CA**2)
            dCBdt = (Fin/Vr)*(CBin_default - CB) + k1*CA - k2*CB
            
            rhoCp = rho * Cp
            # q_rxn will be NEGATIVE (exothermic)
            q_rxn = k1*CA*dH1 + k2*CB*dH2 + k3*(CA**2)*dH3
            
            # CRITICAL FIX HERE: Use MINUS q_rxn (or ensure sign logic adds heat)
            # Since q_rxn is negative, subtracting it adds heat: - (-Heat) = +Heat
            dTrdt = (Fin/Vr)*(Tin_default - Tr) + \
                    (kw * Ar)/(rhoCp * Vr) * (Tk - Tr) - \
                    (1.0/rhoCp) * q_rxn
            
            dTkdt = (Fkin/Vk)*(Tkin_default - Tk) - \
                    (kw * Ar)/(mk * Cpk) * (Tk - Tr)
            
            return [dCAdt, dCBdt, dTrdt, dTkdt]

        # Use 'RK45' or 'LSODA'
        sol = solve_ivp(vdv_ode_python, [0, self.dt], self.state, method='LSODA')
        self.state = sol.y[:, -1]

        # Clamp Temperature to realistic bounds to prevent math errors during training
        self.state[2] = np.clip(self.state[2], 200, 600)
        self.state[3] = np.clip(self.state[3], 200, 600)

        current_CB = self.state[1]
        error = abs(self.setpoint_CB - current_CB)
        reward = 0.1 * (Fin / 700.0) - 0.9 * error
        
        Tr = self.state[2]
        terminated = False
        # Safety limits
        if Tr > 450.0 or Tr < 300.0:
            reward -= 50.0
            terminated = True
        
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return self.state, float(reward), terminated, truncated, {}