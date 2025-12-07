from cstr_env import CstrEnv
env = CstrEnv()
state, _ = env.reset()
print("--------------------------------------------------")
print(f"INITIAL TEMP (Reset): {state[2]} K")
obs, _, _, _, _ = env.step([0,0])
print(f"TEMP AFTER 1 STEP:    {obs[2]:.2f} K")
print("--------------------------------------------------")