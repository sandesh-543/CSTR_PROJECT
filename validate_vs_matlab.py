# validate_vs_matlab.py
import matplotlib.pyplot as plt
from cstr_env import CstrEnv
import numpy as np

env = CstrEnv()
state, _ = env.reset()

# Scenario 1 from MATLAB: 35 mins sim
times, cb_values, tr_values = [], [], []
total_time_min = 0

while total_time_min < 35.0:
    # Logic mimicking vdv_example.m
    sp_cb = 0.9 if total_time_min <= 16.0 else 1.1
    CA, CB, Tr, Tk = state
    
    # PID-like logic from MATLAB example
    Fin = 700.0 * (1 + 0.5 * (sp_cb - CB))
    Fin = np.clip(Fin, 0, 700)
    Fkin = 50.0 if Tr < 400.0 else 300.0
        
    # Step Env
    action_0 = (Fin - 350.0) / 350.0
    action_1 = (Fkin - 200.0) / 200.0
    state, _, _, _, _ = env.step([action_0, action_1])
    
    # Record
    times.append(total_time_min)
    cb_values.append(state[1])
    tr_values.append(state[2])
    total_time_min += (env.dt * 60.0)

# Plot
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(times, cb_values, 'b-', label='Python Model')
plt.title("Validation: Scenario 1 (Compare with MATLAB)")
plt.ylabel("Concentration B (mol/L)")
plt.grid(True)
plt.subplot(2, 1, 2)
plt.plot(times, tr_values, 'orange', label='Python Model')
plt.ylabel("Reactor Temp (K)")
plt.xlabel("Time (min)")
plt.grid(True)
plt.savefig("validation_plot.png")
plt.show()