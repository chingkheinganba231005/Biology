---
title: Docking and binding
label: Structure and drug discovery · Chapter 15
number: "15"
subtitle: How does a molecule actually find its way into a protein pocket, and how do we score the fit? We build a docking engine from scratch, a physics-based scoring function plus a search, watch it slide a ligand into a binding site down an energy funnel, and face the honest truth about what a docking score can and cannot tell you.
notebook: docking.ipynb
time: About 3 hours
needs: Chapters 11 and 14
prev: ../14-qsar/index.html
prev_title: 14 · QSAR and virtual screening
next: ../16-pkpd/index.html
next_title: 16 · Pharmacokinetics and dosing
---

Chapter 14 predicted potency from a molecule's fingerprint, knowing nothing about the protein. **Docking** is the opposite idea: take the protein's 3D structure (chapter 11) and ask, *where and how tightly does this molecule physically bind?* A docking program slides, spins and flexes a candidate molecule inside the binding pocket, looking for the pose with the lowest energy, then scores how good that fit is. It is the workhorse of structure-based drug design. We build a small but real one, scoring function and search, so the magic becomes mechanics.

:::eli5
A drug works by plugging into a pocket on a protein, like a key in a lock. Docking is a program that tries, very fast, millions of ways to wiggle a candidate key into the lock, and for each one measures how snugly it sits (no bad bumps, good contacts, charges matching). It keeps the best fit and gives it a score. Run it on a catalogue of a million molecules and you get a ranked shortlist of keys worth testing in the lab. The hard part is that the score is a rough guess, good enough to sort molecules, not good enough to trust a single number.
:::

## Two halves of every docking program

Every docking method, from our toy to commercial AutoDock or Glide, is built from two pieces:

- A **scoring function**: given one exact arrangement (a *pose*) of the ligand in the pocket, return an energy. Low energy = good fit.
- A **search**: explore the astronomically many possible poses (position, orientation, and twists of rotatable bonds) to find the lowest-energy one.

Get either wrong and docking fails: a perfect search with a bad score finds the wrong pose confidently; a perfect score with a weak search never finds the right pose at all. We build each in turn, in 2D so we can *see* everything, then name what changes in real 3D.

## The scoring function: a sum of simple physics

The energy of a pose is a sum over every ligand-atom / protein-atom pair. Two terms carry most of the story (prerequisite P2, P5):

- **Van der Waals** (shape fit): atoms attract weakly at the right distance but repel ferociously if they overlap. The classic **Lennard-Jones** form $4\varepsilon\big[(\sigma/r)^{12}-(\sigma/r)^{6}\big]$ captures both: a gentle well at the ideal contact distance, a steep wall for clashes.
- **Electrostatics** (charge matching): opposite charges attract, like charges repel, following Coulomb's $q_1q_2/r$. This rewards a positively charged group sitting next to a negative hot-spot in the pocket.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import minimize
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

def lj(r, eps=1.0, sigma=1.0):
    sr6 = (sigma / r) ** 6
    return 4 * eps * (sr6 ** 2 - sr6)

r = np.linspace(0.9, 3.0, 300)
fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.plot(r, lj(r), color="#5b3a8c", lw=2)
ax.axhline(0, color="0.7", lw=0.8)
ax.axvline(2 ** (1 / 6), color="#c2416b", ls="--", label="ideal contact (deepest well)")
ax.fill_between(r, lj(r), 0, where=(r < 2 ** (1 / 6)), color="#c2416b", alpha=0.12)
ax.set_ylim(-1.4, 2.2); ax.set_xlabel("distance between two atoms"); ax.set_ylabel("energy")
ax.legend(); ax.set_title("Lennard-Jones: weak pull at the right distance, hard wall for a clash")
save_fig("lj"); plt.show()
```

![Figure 15-1. The Lennard-Jones potential. To the right of the dashed line atoms attract mildly; cross it and the energy rockets, the "steric clash" that a good pose must avoid. This single curve is what makes shape complementarity matter.](images/lj.png)

The deep well sits where two atoms *just touch*: docking's shape complementarity is nothing more than many atom pairs trying to sit at the bottom of their wells at once, without any pair climbing the repulsive wall.

## A pocket, a ligand, and a score

We lay out a receptor as a ring of atoms forming a concave **pocket** (a bowl open to the right), with a negatively charged **hot-spot** deep inside. The ligand is a small rigid shape with one positively charged tip. A pose is three numbers: how far to slide it in $x$ and $y$, and how much to spin it, $(t_x, t_y, \theta)$. The score transforms the ligand by that pose and sums the physics over all pairs.

```python
# receptor: atoms arranged as a bowl that opens to the right
ang = np.linspace(np.pi * 0.42, np.pi * 1.58, 15)
rec = np.c_[2.3 * np.cos(ang) - 1.4, 2.3 * np.sin(ang)]
rec_q = np.zeros(len(rec)); rec_q[6] = rec_q[7] = rec_q[8] = -0.7   # a polar hot-spot at the back

# ligand in its own coordinates: a little 4-atom molecule with one positive tip
lig0 = np.array([[0.0, 0.0], [0.85, 0.35], [1.7, 0.0], [0.85, -0.5]])
lig_q = np.array([0.9, 0.0, 0.0, 0.0])

def transform(pose):
    tx, ty, th = pose
    c, s = np.cos(th), np.sin(th)
    return lig0 @ np.array([[c, s], [-s, c]]) + np.array([tx, ty])

def score(pose, sigma=0.95, eps=0.3, k_elec=3.5):
    L = transform(pose)
    d = np.linalg.norm(L[:, None, :] - rec[None, :, :], axis=2)
    d = np.clip(d, 0.72, None)                      # keep the repulsive wall finite
    e_vdw = lj(d, eps=eps, sigma=sigma).sum()
    e_elec = (k_elec * (lig_q[:, None] * rec_q[None, :]) / d).sum()
    return e_vdw + e_elec

print("score of a clashing pose (ligand jammed into the wall):", round(score((-0.8, 0.0, 0.0)), 1))
print("score of a pose far outside the pocket:               ", round(score((3.5, 2.0, 0.0)), 1))
print("score of a hand-placed pose inside the pocket:        ", round(score((0.2, 0.0, np.pi)), 1))
```

A clash gives a big positive (bad) energy, a molecule floating away gives roughly zero (no contacts), and a snug pose gives a negative (favourable) energy. The whole job of docking is to find the most negative one.

## The energy landscape is a funnel

Before searching, let us look at what the search is climbing down. For a grid of positions (taking the best rotation at each point) we draw the score as a contour map. A good binding site shows up as a **funnel**: a broad basin draining toward one low point.

```python
gx = np.linspace(-1.8, 3.6, 110); gy = np.linspace(-3, 3, 110)
Emap = np.empty((len(gy), len(gx)))
rots = np.linspace(0, 2 * np.pi, 12, endpoint=False)
for i, yy in enumerate(gy):
    for j, xx in enumerate(gx):
        Emap[i, j] = min(score((xx, yy, th)) for th in rots)

fig, ax = plt.subplots(figsize=(6.6, 5.2))
cf = ax.contourf(gx, gy, np.clip(Emap, -3.5, 4), levels=30, cmap="viridis")
fig.colorbar(cf, label="best score at this position (lower = better)")
ax.scatter(rec[:, 0], rec[:, 1], c=rec_q, cmap="coolwarm", vmin=-0.7, vmax=0.7, s=55, edgecolor="k", lw=0.6, zorder=3)
ax.set_title("The binding pocket is an energy funnel"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
save_fig("landscape"); plt.show()
best_grid = Emap.min()
R["funnel_depth"] = f"{best_grid:.1f}"
```

![Figure 15-2. The scoring energy over the plane (dark blue = low = favourable). The receptor atoms are dots, red where negatively charged. There is a clear dark basin inside the bowl: the pocket. Search is the problem of finding the bottom of that basin without checking every point.](images/landscape.png)

The funnel is why docking is possible at all. If the landscape were flat with one tiny spike of goodness, no search could find it. Real pockets, shaped by evolution to bind things, usually have a funnel, though often a rugged one with several competing basins.

## The search: try many starts, slide down each

The landscape has local dips (a ligand can get wedged in a side orientation), so a single downhill run can get stuck. The classic fix is **random-restart local search**: scatter many starting poses, slide each one downhill to its nearest minimum, and keep the best. We use a derivative-free local optimiser (Nelder-Mead) for the downhill part.

```python
def dock(n_starts=150, seed=0):
    rng = np.random.default_rng(seed)
    best, finals = None, []
    for _ in range(n_starts):
        x0 = [rng.uniform(-1, 3), rng.uniform(-2.5, 2.5), rng.uniform(0, 2 * np.pi)]
        res = minimize(score, x0, method="Nelder-Mead",
                       options=dict(xatol=1e-3, fatol=1e-3, maxiter=500))
        finals.append(res.fun)
        if best is None or res.fun < best.fun:
            best = res
    return best, np.array(finals)

best, finals = dock()
hit_rate = (finals < best.fun + 0.3).mean()
print(f"best docking score {best.fun:.2f}")
print(f"best pose: slide x={best.x[0]:.2f}, y={best.x[1]:.2f}, spin={np.degrees(best.x[2]) % 360:.0f} deg")
print(f"{hit_rate:.0%} of the {len(finals)} random starts found a pose within 0.3 of the best")
R["best_score"] = f"{best.fun:.2f}"; R["hit_rate"] = f"{hit_rate:.0%}"
```

The best score our engine finds is {{best_score}}, and about {{hit_rate}} of random starts reach it, the rest get trapped in shallower side-minima, which is exactly why you must try many starts and never trust a single run. This stochasticity is real: run a commercial docker twice and you can get two different "best" poses.

```python
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
# left: the pose found, drawn in the pocket
a1.scatter(rec[:, 0], rec[:, 1], c=rec_q, cmap="coolwarm", vmin=-0.7, vmax=0.7, s=70, edgecolor="k", lw=0.6)
Lb = transform(best.x)
a1.plot(*np.vstack([Lb, Lb[0]]).T, "-o", color="#5b3a8c", lw=2, ms=9, label="docked ligand")
a1.scatter(*Lb[0], color="#c2416b", s=120, zorder=4, label="charged tip")
a1.set_title(f"Best pose (score {best.fun:.2f})"); a1.set_aspect("equal"); a1.legend(fontsize=9)
# right: distribution of the final scores from all random starts
a2.hist(finals, bins=28, color="#5b3a8c")
a2.axvline(best.fun, color="#c2416b", ls="--", label="best found")
a2.set_xlabel("final score of a random start"); a2.set_ylabel("count"); a2.set_title("Many starts, one winner"); a2.legend(fontsize=9)
save_fig("pose_and_starts"); plt.show()
```

![Figure 15-3. Left: the lowest-energy pose the search found; the charged tip (pink) nestles against the negative hot-spot at the back of the pocket, and the body packs against the walls. Right: the final scores of all random starts; most land in a few distinct basins, and only the lucky ones reach the global best (dashed).](images/pose_and_starts.png)

::playground animations/dock_lab.html 640

The playground above is this exact scoring function in your browser: drag the ligand around the pocket, spin it, and watch the score; or press **Auto-dock** to watch the random-restart search hunt for the funnel bottom.

## From score to binding strength

What does the number *mean*? Binding is governed by the **free energy** $\Delta G$, which sets the dissociation constant $K_d$ (prerequisite P13) through
$$\Delta G = RT \ln K_d,$$
so a more negative $\Delta G$ (tighter binding) means a smaller $K_d$. At body temperature $RT \approx 0.6$ kcal/mol, so every extra 1.4 kcal/mol of binding tightens $K_d$ roughly tenfold. A docking score is a *model* of $\Delta G$, and a crude one: it usually omits the biggest, hardest term of all.

:::idea
The single hardest thing in docking is **entropy and water**. Before binding, both ligand and pocket are wrapped in moving water molecules and the ligand is tumbling freely. Binding freezes the ligand in place (an entropy cost) and squeezes water out of the pocket (an entropy *gain*, the "hydrophobic effect"). These opposing entropic terms are large and partly cancel, so $\Delta G$ is a small difference of big numbers, which is why even good scoring functions are only accurate to a couple of kcal/mol. A rotatable-bond count is often subtracted as a rough entropy penalty for freezing a floppy molecule.
:::

## The honest truth: docking ranks, it does not measure

Because the score is approximate, its real job is **ranking**, the same lesson as chapter 14. It can usually tell a plausible binder from a non-binder and enrich a shortlist, but it cannot reliably say whether this molecule binds at 5 nM or 50 nM. We make this concrete: take a handful of ligands of differing charge and size, dock each, and compare the docking score to a "truth" we define. The scores track the truth in *order* but scatter around the line.

```python
rng = np.random.default_rng(1)
ligands = []
for tipq, scale in [(1.2, 1.05), (0.9, 1.0), (0.6, 1.0), (0.3, 0.95), (0.0, 0.9), (-0.4, 1.0)]:
    ligands.append((tipq, scale))

def score_variant(pose, tipq, scale):
    L = transform(pose) * scale
    d = np.clip(np.linalg.norm(L[:, None, :] - rec[None, :, :], axis=2), 0.72, None)
    q = lig_q.copy(); q[0] = tipq
    return lj(d, eps=0.3, sigma=0.95).sum() + (3.5 * (q[:, None] * rec_q[None, :]) / d).sum()

dock_scores, truth = [], []
for tipq, scale in ligands:
    best_v = min((minimize(lambda p: score_variant(p, tipq, scale),
                           [rng.uniform(-1, 3), rng.uniform(-2, 2), rng.uniform(0, 6.28)],
                           method="Nelder-Mead", options=dict(maxiter=500)).fun) for _ in range(40))
    dock_scores.append(best_v)
    truth.append(-2.5 - 2.0 * tipq - 0.5 * scale + rng.normal(0, 0.25))   # a pretend "measured" dG

dock_scores, truth = np.array(dock_scores), np.array(truth)
order_true = np.argsort(truth); order_dock = np.argsort(dock_scores)
from scipy.stats import spearmanr
rho = spearmanr(dock_scores, truth).correlation
fig, ax = plt.subplots(figsize=(6, 4.6))
ax.scatter(truth, dock_scores, s=70, color="#5b3a8c")
ax.set_xlabel("'true' binding free energy (more negative = tighter)")
ax.set_ylabel("docking score"); ax.set_title(f"Docking ranks binders (Spearman ρ = {rho:.2f})")
save_fig("rank"); plt.show()
R["rho"] = f"{rho:.2f}"
```

![Figure 15-4. Docking score versus a pretend true binding energy for six ligands. The points rise together, tighter binders get lower scores, so the *ranking* is right (Spearman ρ here is high), but the scatter means the absolute score is not a reliable affinity. Use docking to sort, then measure the top few in the lab.](images/rank.png)

The rank correlation is {{rho}}: the engine orders these binders well even though no single score is an accurate affinity. That is precisely how docking is used in practice, as a fast filter feeding the expensive, trustworthy experiment, and it pairs naturally with the QSAR models of chapter 14 (one knows the protein, the other learns from data; consensus between them is stronger than either alone).

## What changes in real 3D

Our toy keeps the essentials; a production docker adds, not replaces:

| Toy here | Real docking |
|---|---|
| 3 numbers (x, y, θ) | 6 rigid-body numbers **plus one angle per rotatable bond** (flexible ligand) |
| 15 pocket atoms, fixed | thousands of protein atoms, sometimes a flexible side-chain or two |
| LJ + Coulomb | adds hydrogen-bond, desolvation and entropy terms, often empirically fitted |
| grid + restarts | genetic algorithms, simulated annealing, or incremental fragment growth |
| our `score` | AutoDock Vina, Glide, GOLD, DiffDock (a learned 3D model) |

The ideas, pose plus score, funnel, ranking-not-measuring, carry over unchanged. If you understand why our charged tip found the hot-spot, you understand what Vina is doing with a million atoms.

## Summary

| Idea | One line |
|---|---|
| Docking | find the best pose of a ligand in a pocket, and score it |
| Scoring function | an energy for one pose, mostly van der Waals + electrostatics |
| Lennard-Jones | attraction at the right distance, hard wall for clashes |
| Search | explore poses; random-restart local minimisation here |
| Energy funnel | a good pocket drains toward one low-energy basin |
| ΔG = RT ln K_d | binding free energy sets affinity; ~1.4 kcal/mol per 10× |
| Ranks, not measures | trust the order of scores, not their absolute value |

:::check
1. Name the two halves every docking program is built from, and what goes wrong if either is weak. *(Scoring and search; a weak score finds the wrong pose confidently, a weak search never finds the right pose.)*
2. Why does the Lennard-Jones term make shape matter? *(Atoms want to sit at the bottom of their wells; a clash climbs the steep repulsive wall, so poses that overlap atoms are punished hard.)*
3. Why run many random starts instead of one minimisation? *(The landscape has local minima; a single downhill run can get stuck, so you restart many times and keep the best.)*
4. A docking score says −9.2. Can you conclude the molecule binds at a specific nanomolar affinity? *(No; the score ranks reliably but is not an accurate absolute ΔG. Measure the top hits.)*
5. What is the largest source of error in a docking score, and why? *(Entropy and water, a small difference of large opposing terms, hard to compute.)*
:::

:::exercise
Make the ligand flexible. (a) Add a rotatable bond by splitting the ligand into two rigid parts joined at an atom, and give the pose a fourth number, the torsion angle, that rotates the second part about the joint. (b) Re-run the search over the four-dimensional pose. (c) Does the best score improve, and does the search get harder (more starts needed to find the best)? (d) In one paragraph, relate what you see to why flexible ligands are much slower to dock than rigid ones, and to the entropy penalty of freezing a floppy molecule when it binds.
:::

<details><summary>Solution sketch</summary>

```python
# split the ligand: atoms 0-1 are the "core", atoms 2-3 hang off atom 1 and can twist
core = lig0[:2]; tail0 = lig0[2:] - lig0[1]          # tail relative to the joint (atom 1)

def transform4(pose):
    tx, ty, th, tor = pose
    c, s = np.cos(th), np.sin(th); Rb = np.array([[c, s], [-s, c]])
    ct, st = np.cos(tor), np.sin(tor); Rt = np.array([[ct, st], [-st, ct]])
    joint = lig0[1]
    tail = (tail0 @ Rt) + joint                      # twist the tail about the joint
    return np.vstack([core, tail]) @ Rb + np.array([tx, ty])

def score4(pose):
    L = transform4(pose)
    d = np.clip(np.linalg.norm(L[:, None, :] - rec[None, :, :], axis=2), 0.72, None)
    return lj(d, eps=0.3, sigma=0.95).sum() + (3.5 * (lig_q[:, None] * rec_q[None, :]) / d).sum()

rng = np.random.default_rng(2)
best4 = min((minimize(score4, [rng.uniform(-1, 3), rng.uniform(-2, 2), rng.uniform(0, 6.28), rng.uniform(0, 6.28)],
                      method="Nelder-Mead", options=dict(maxiter=800)).fun) for _ in range(300))
print(f"rigid best {best.fun:.2f}  vs  flexible best {best4:.2f}")
```

The flexible ligand can usually reach a *lower* score, because the extra torsion lets it mould itself to the pocket instead of fitting as one fixed shape. But the search space gained a whole dimension, so you need many more random starts to find that best pose reliably, and in real docking every added rotatable bond multiplies the difficulty. This is the computational face of the same physics in the entropy box: a floppy molecule has many shapes to try (slow to dock) and pays an entropy penalty when binding freezes it into just one, which is why drug designers often *rigidify* a lead (lock a floppy bond into a ring) to boost both potency and dockability.

</details>
