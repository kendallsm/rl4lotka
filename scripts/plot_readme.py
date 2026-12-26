"""Genera las figuras del README (docs/).

Primero hay que evaluar los agentes:  python scripts/evaluate.py --episodes 200
Luego, desde la raiz del repositorio: python scripts/plot_readme.py
"""
import argparse
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl4lotka import envs  # noqa: F401  (registra los entornos)
from rl4lotka.train.sb3 import algorithm

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="csv")
parser.add_argument("--out", default="docs")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})

# 1. duracion de los episodios
MODELOS = ["model_1_3", "model_1_2_1", "model_2_3"]
AGENTES = [("Sin pesca", "No harvest"), ("Esfuerzo 0.1", "Fixed effort 0.1"),
           ("Esfuerzo 0.3", "Fixed effort 0.3"), ("PPO", "PPO"), ("TQC", "TQC")]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True, layout="constrained")
for ax, m in zip(axes, MODELOS):
    df = pd.read_csv(os.path.join(args.csv, f"{m}_rew.csv"))
    for i, (clave, _) in enumerate(AGENTES):
        largo = df.loc[df["agent"] == clave, "length"].to_numpy()
        color = "#0072B2" if clave in ("PPO", "TQC") else "#767676"
        y = len(AGENTES) - 1 - i
        ax.scatter(largo, y + rng.uniform(-0.2, 0.2, largo.size), s=5, color=color, alpha=0.25, lw=0)
        ax.plot([np.median(largo)] * 2, [y - 0.32, y + 0.32], color="black", lw=2.5)
    ax.axvline(200, color="#999999", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(0, 208)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_title(m)
    ax.set_yticks(range(len(AGENTES)), [n for _, n in AGENTES][::-1])
fig.supxlabel("Steps before a species collapses (episode ends at 200)", fontsize=11)
fig.savefig(os.path.join(args.out, "survival.png"), dpi=200)

# 2. trayectorias de una corrida, misma semilla
config = {"reward_type": "equilibrium", "c_CE": 1.4}
env = gym.make("model_2_3", config=config).unwrapped
agente = algorithm("PPO").load("saved_agents/PPO-model_2_3-inestable.zip", device="cpu")
roles = ["A (predator)", "B (predator)", "C (prey, harvested)", "D (prey)", "E (prey, harvested)"]
colores = ["#D55E00", "#CC79A7", "#0072B2", "#767676", "#009E73"]
estilos = ["-", "--", "-", ":", "--"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, layout="constrained")
for ax, usar, titulo in [(axes[0], False, "No harvest: a species collapses"),
                         (axes[1], True, "PPO controls the harvest of C and E")]:
    obs, _ = env.reset(seed=0)
    pops = [env.population()]
    fin = False
    while not fin:
        accion = agente.predict(obs, deterministic=True)[0] if usar else np.zeros(2, dtype=np.float32)
        obs, _, colapso, tiempo, info = env.step(accion)
        pops.append(info["population"])
        fin = colapso or tiempo
    pops = np.array(pops)
    for i in range(5):
        ax.plot(pops[:, i], color=colores[i], ls=estilos[i], lw=1.8, label=roles[i])
    if colapso:
        ax.plot(len(pops) - 1, pops[-1].min(), "x", color="black", ms=9, mew=2)
    ax.axhline(env.threshold, color="black", lw=0.8, ls=(0, (1, 3)))
    ax.set_xlim(0, 204)
    ax.set_ylim(0, None)
    ax.set_title(titulo)
    ax.set_xlabel("Step")
axes[0].set_ylabel("Population")
axes[0].text(202, float(env.threshold) + 0.012, "collapse threshold", ha="right", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
fig.savefig(os.path.join(args.out, "trajectories.png"), dpi=200)
