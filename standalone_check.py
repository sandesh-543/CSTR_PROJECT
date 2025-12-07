# standalone_check.py
import numpy as np
from scipy.integrate import solve_ivp

# --- 1. HARDCODED PHYSICS (We verify these are HOT) ---
# Parameters
rho = 0.9342; Cp = 3.01; kw = 4032.0; Ar = 0.215; Vr = 10.0
mk = 5.0; Cpk = 2.0; Vk = 10.0
k10 = 1.287e12; k20 = 1.287e12; k30 = 9.043e12
EA1_R = 9758.3; EA2_R = 9758.3; EA3_R = 8560.0
dH1 = 4.2; dH2 = -11.0; dH3 = -41.85

# INPUTS: THESE MUST BE 380.0
Tin_default  = 380.0 
Tkin_default = 380.0 
CAin_default = 5.1
CBin_default = 0.0

# --- 2. THE SIMULATION LOGIC ---
def run_one_step():
    # Initial State: [CA, CB, Tr, Tk] -> ALL HOT
    state = np.array([5.1, 0.0, 380.0, 380.0])
    
    # Action: 0 (which means Fin=350, Fkin=200)
    Fin  = 350.0 
    Fkin = 200.0 
    dt = 30.0 / 3600.0 # 30 seconds

    def vdv_ode_python(t, x):
        CA, CB, Tr, Tk = x
        
        # Kinetics
        k1 = k10 * np.exp(-EA1_R / Tr)
        k2 = k20 * np.exp(-EA2_R / Tr)
        k3 = k30 * np.exp(-EA3_R / Tr)
        
        # Mass Balance
        dCAdt = (Fin/Vr)*(CAin_default - CA) - k1*CA - k3*(CA**2)
        dCBdt = (Fin/Vr)*(CBin_default - CB) + k1*CA - k2*CB
        
        # Energy Balance
        rhoCp = rho * Cp
        q_rxn = k1*CA*dH1 + k2*CB*dH2 + k3*(CA**2)*dH3
        
        # CHECKPOINT: Print the driving forces
        if t == 0:
            feed_heat = (Fin/Vr)*(Tin_default - Tr)
            jacket_heat = (kw * Ar)/(rhoCp * Vr) * (Tk - Tr)
            print(f"   DEBUG -> Feed Term: {feed_heat:.2f} (Should be 0.0)")
            print(f"   DEBUG -> Jacket Term: {jacket_heat:.2f} (Should be 0.0)")
            print(f"   DEBUG -> Reaction Heat: {q_rxn:.2f} (Should be negative/exothermic)")

        dTrdt = (Fin/Vr)*(Tin_default - Tr) + \
                (kw * Ar)/(rhoCp * Vr) * (Tk - Tr) + \
                (1.0/rhoCp) * q_rxn
        
        dTkdt = (Fkin/Vk)*(Tkin_default - Tk) - \
                (kw * Ar)/(mk * Cpk) * (Tk - Tr)
        
        return [dCAdt, dCBdt, dTrdt, dTkdt]

    # Solve
    sol = solve_ivp(vdv_ode_python, [0, dt], state, method='LSODA')
    new_state = sol.y[:, -1]
    
    return state, new_state

# --- 3. RUN IT ---
print("--- RUNNING STANDALONE PHYSICS CHECK ---")
start, end = run_one_step()
print("-" * 40)
print(f"Start Temp: {start[2]} K")
print(f"End Temp:   {end[2]:.2f} K")
print("-" * 40)

if end[2] > 370.0:
    print("✅ SUCCESS! The reactor stayed HOT.")
else:
    print("❌ FAILURE. The reactor cooled down.")