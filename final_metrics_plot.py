# final_metrics_plot.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from stable_baselines3 import TD3
from cstr_env import CstrEnv
from pid import PID

# Setup
env = CstrEnv()
model = TD3.load("models/cstr_td3")
# Change Kp to negative (-200.0)
# This tells PID: "If concentration is too low, SLOW DOWN the flow."
pid = PID(Kp=-200.0, Ki=-10.0, Kd=-2.0, setpoint=1.0)

steps = 300
dt = env.dt
time_log, setpoint_log = [], []
rl_cb_log, pid_cb_log = [], []

# --- 1. RL Run ---
obs, _ = env.reset()
for _ in range(steps):
    action, _ = model.predict(obs)
    obs, _, _, _, _ = env.step(action)
    rl_cb_log.append(obs[1])

# --- 2. PID Run ---
obs, _ = env.reset()
curr_Cb = obs[1]
pid.integral, pid.prev_error = 0, 0
for _ in range(steps):
    # PID logic for Feed Rate
    # Base flow 350, PID adjusts around it
    flow_adjustment = pid.compute(curr_Cb, dt)
    target_flow = 350.0 + flow_adjustment
    
    # Convert to Action [-1, 1]
    action_0 = np.clip((target_flow - 350.0) / 350.0, -1, 1)
    
    obs, _, _, _, _ = env.step([action_0, 0]) 
    curr_Cb = obs[1]
    pid_cb_log.append(curr_Cb)
    
    time_log.append(len(time_log) * dt * 60) # mins
    setpoint_log.append(1.0)

# --- 3. Metrics & Plot ---
y_true = np.array(setpoint_log)
y_rl, y_pid = np.array(rl_cb_log), np.array(pid_cb_log)

r2_rl = r2_score(y_true, y_rl)
r2_pid = r2_score(y_true, y_pid)
iae_rl = np.sum(np.abs(y_true - y_rl)) * dt
iae_pid = np.sum(np.abs(y_true - y_pid)) * dt

print(f"RL R2: {r2_rl:.4f} | PID R2: {r2_pid:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(time_log, rl_cb_log, 'b-', linewidth=2, label=f'RL Agent (TD3) [R²={r2_rl:.2f}]')
plt.plot(time_log, pid_cb_log, 'r--', linewidth=2, label=f'PID Controller [R²={r2_pid:.2f}]')
plt.plot(time_log, setpoint_log, 'g:', linewidth=2, label='Setpoint')
plt.xlabel('Time (min)')
plt.ylabel('Concentration B (mol/L)')
plt.title('Final Results: RL vs PID Control')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('final_result_with_metrics.png')
plt.show()