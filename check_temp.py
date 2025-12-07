from cstr_env import CstrEnv
env = CstrEnv()
state, _ = env.reset()
print("-" * 30)
print(f"STARTING TEMP: {state[2]} K")
print("-" * 30)