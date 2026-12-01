#Two-pathway Oja switching model on toy data: phases 1 (asymmetric) -> 2 (symmetric) -> 3 (asymmetric).
#Input is uncentred in every phase; the pathways differ only in the gain on the bias inside learning.
#The full state (w1, w2, b1, b2, eta, polarities, errors, gate units) is carried across phases.
import os
import random
import numpy as np
import torch

from load_data import load_data
from train import train_oja_switch, oriented_readouts
from utils import find_tuning

from parameters import *

torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

noise_kw = dict(noise_or=noise_group, noise_ur=noise_group, noise_bg=noise_common,
                noise_independent=noise_independent, centering=False, seed=seed)

# Data: phase 1 and 3 use the asymmetric representation, phase 2 the symmetric one
_, _, X1, y1, _, _, _ = load_data(n_neurons=1000, p_over=0.8, phase="1", **noise_kw)
# phase-2 tuning assignment drawn independently of phase 1 (different pref_seed)
_, _, X2, y2, _, _, _ = load_data(n_neurons=1000, p_over=0.5, phase="2", pref_seed=1000 + seed, **noise_kw)
tunings_p1 = find_tuning(torch.tensor(X1), torch.tensor(y1), min_abs_dprime=0.2, seed=seed)
tunings_p2 = find_tuning(torch.tensor(X2), torch.tensor(y2), min_abs_dprime=0.2, seed=seed)
data = {"1": (X1, y1), "2": (X2, y2), "3": (X1, y1)}

results, state = {}, None
for phase in ["1", "2", "3"]:
    print("phase", phase)
    X, y = data[phase]
    X, y = torch.tensor(X).float(), torch.tensor(y)
    w1, b1, w2, b2, eta, acc_arr, gate_arr, err_arr, state = train_oja_switch(X, y, init_state=state)

    (w1o, b1o), (w2o, b2o) = oriented_readouts(state)
    
    g_end = gate_arr[-1]
    w_sel, b_sel = (w2o, b2o) if g_end >= 0.5 else (w1o, b1o)      # symmetric cut-off
    print(f"  gate at end = {g_end:.3f} -> {'pathway 2 (gain 1, balanced)' if g_end >= 0.5 else 'pathway 1 (gain 0, summing)'}")

    results[phase] = dict(w=w_sel, b=b_sel, w1=w1o, b1=b1o, w2=w2o, b2=b2o, gate_end=g_end,
                          acc_arr=acc_arr, gate_arr=gate_arr, err_arr=err_arr,
                          state={k: (v.clone() if torch.is_tensor(v) else v) for k, v in state.items()})

file_ending = "_noise_gp_co_ind_" + str(noise_group) + "_" + str(noise_common) + "_" + str(noise_independent) + "_seed_" + str(seed) + ".pt"
learning_rule_dir = learning_rule + "_switching"
root = os.environ.get("TOY_ROOT", "/home/dvoina/myproj1/fast_and_slow_p1/different_learning_rules/toy_data/")
out_dir = os.path.join(root, "results", learning_rule_dir)
os.makedirs(out_dir, exist_ok=True)

for phase, r in results.items():
    torch.save(r["w"].clone(), os.path.join(out_dir, f"weights_phase{phase}" + file_ending))
    torch.save(torch.tensor(r["b"]), os.path.join(out_dir, f"bias_phase{phase}" + file_ending))
    torch.save(r["acc_arr"], os.path.join(out_dir, f"acc_arr_p{phase}" + file_ending))
    torch.save(r, os.path.join(out_dir, f"all_phase{phase}" + file_ending))     # both readouts, gate, errors, state

torch.save(tunings_p1[0], os.path.join(out_dir, "tuning_stim0" + file_ending))
torch.save(tunings_p1[1], os.path.join(out_dir, "tuning_stim1" + file_ending))
torch.save(tunings_p2[0], os.path.join(out_dir, "tuning_stim0_phase2" + file_ending))
torch.save(tunings_p2[1], os.path.join(out_dir, "tuning_stim1_phase2" + file_ending))