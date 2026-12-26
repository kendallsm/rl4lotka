# rl4lotka

**Reinforcement learning to keep unstable food webs from collapsing.**

An agent observes the population of every species in a Lotka-Volterra food web and decides, at each step, what fraction of some of them to harvest. The question is whether harvest alone can hold the community near an equilibrium that is unstable without control.

![Populations over time without harvest and with the PPO agent](docs/trajectories.png)

*Food web `model_2_3`, same random seed. Without harvest, prey C falls below the collapse threshold after about 55 steps. With PPO choosing the harvest of C and E, all five species persist for the full 200 steps.*

## Results

Preliminary. Each entry is the mean over 200 episodes of at most 200 steps. The reward is at most 1 per step, so 200 is the ceiling.

| Policy | `model_1_3` | `model_1_2_1` | `model_2_3` |
|---|---|---|---|
| No harvest | 45.0 (0%) | 53.5 (0%) | 46.0 (0%) |
| Fixed effort 0.1 | 43.4 (0%) | 54.4 (0%) | 52.1 (0%) |
| Fixed effort 0.3 | 10.9 (0%) | 0.4 (0%) | 40.4 (0%) |
| **PPO** | **191.5 (100%)** | 53.9 (0%) | **191.8 (100%)** |
| **TQC** | 177.1 (100%) | **176.8 (100%)** | 189.8 (100%) |

*Mean episode reward, with the share of episodes in which no species collapsed.*

![Episode length per policy and food web](docs/survival.png)

*Each dot is one episode; the black bar is the median.*

- **Feedback matters.** No constant effort between 0 and 0.3 kept all species alive in any of the three webs. The trained agents do it by reacting to the state.
- **PPO fails on `model_1_2_1`.** It learned to never harvest, so it behaves like the no-harvest policy. TQC solves the same web with small harvests of about 6.5% per step.

**Limitations:** there is one training run per algorithm and web, so the variation between training seeds is unknown. Training budgets also differ: 1,000,000 steps for PPO, 250,000 for TQC, and 300,000 for TQC on `model_1_3`, which was stopped there on purpose.

## Food webs

| Environment | Species | Structure | Harvested |
|---|---|---|---|
| `model_1_2` | 3 | Predator A eats prey B and C | B and C |
| `model_1_3` | 4 | Predator D eats prey A, B and C; B competes with A and C | A, B, C |
| `model_1_2_1` | 4 | Top predator A eats B and C, which both eat D | B, C |
| `model_2_3` | 5 | Predator A eats C and D; predator B eats D and E | C, E |

The last three follow the generalized Lotka-Volterra equations with multiplicative noise:

$$\frac{dx_i}{dt} = x_i \left( r_i + \sum_j A_{ij} x_j \right)$$

Their interior equilibrium solves $A x^* = -r$. The default parameters give a stable equilibrium. The experiments above strengthen competition between species (and, in `model_1_3`, the self-limitation of A) so that at least one eigenvalue of the Jacobian has a positive real part.

`model_1_2` uses a saturating predation term instead, and its reference point is estimated by simulation. It has no trained agent yet.

**Reward.** With `reward_type="equilibrium"`, used here, the reward at each step is

$$R = \exp\left(-\frac{\lVert x - x^* \rVert}{\lVert x^* \rVert}\right)$$

If any population falls to 0.05 or below, the episode ends with a penalty of $100/(t+1)$. The options `"harvest"` and `"harvest_equilibrium"` reward the catch, alone or weighted by the distance to equilibrium.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/kendallsm/rl4lotka.git
cd rl4lotka
pip install -e .
pip install pandas matplotlib seaborn tqdm rich   # evaluation, figures and progress bar
```

## Usage

Train an agent:

```bash
python scripts/train.py --algo TQC --model model_1_2_1 --steps 250000 \
    --id inestable --config reward_type=equilibrium c_BC=0.4 --progress
```

Evaluate every agent listed in `log.txt` and redraw the figures:

```bash
python scripts/evaluate.py --episodes 200
python scripts/plot_readme.py
```

Check a food web without harvest:

```bash
python scripts/env_checks.py model_1_3
```

Or use it from Python:

```python
from rl4lotka import train

save_id, options = train({
    "algo": "PPO",
    "model": "model_2_3",
    "total_timesteps": 1_000_000,
    "save_path": "saved_agents",
    "config": {"reward_type": "equilibrium", "c_CE": 1.4},
})
```

## Repository structure

```
src/envs/         Gymnasium environments, parameters and equilibria
src/train/        Training with Stable-Baselines3 (PPO, RecurrentPPO, TQC)
src/evaluate.py   Episode evaluation and fixed-effort policies
scripts/          Command-line scripts
saved_agents/     Trained agents used in the results
log.txt           Configuration of each training run
```

Code comments are in Spanish.

## Author

Kendall Salazar, physics student at the University of Costa Rica.

Advisor: Felipe Montealegre Mora, PhD.
