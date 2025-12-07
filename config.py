# config.py
import numpy as np

# --- 1. Reactor / Physical (from vdv_params.m) ---
rho = 0.9342       # kg/L
Cp  = 3.01         # kJ/kg/K
kw  = 4032.0       # kJ/m^2/h/K
Ar  = 0.215        # m^2
Vr  = 10.0         # L (Reactor Volume)

# --- Jacket Properties ---
mk  = 5.0          # kg
Cpk = 2.0          # kJ/kg/K
Vk  = 10.0         # L 

# --- 2. Kinetics (Standard Van de Vusse) ---
k10 = 1.287e12     # h^-1
k20 = 1.287e12     # h^-1
k30 = 9.043e9     # L/mol/h

# Activation Energies (Kelvin)
EA1_R = 9758.3
EA2_R = 9758.3
EA3_R = 8560.0

# Enthalpies (kJ/mol)
dH1 = 4.2       # Endothermic
dH2 = -11.0     # Exothermic
dH3 = -41.85    # Exothermic

# --- 3. Defaults ---
# CRITICAL: These must be 380.0 to match MATLAB
CAin_default = 5.1 
CBin_default = 0.0
Tin_default  = 380.0 
Tkin_default = 380.0 

# Operating Constraints
min_Fin, max_Fin   = 0.0, 700.0   
min_Fkin, max_Fkin = 0.0, 400.0