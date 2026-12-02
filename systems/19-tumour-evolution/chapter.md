---
title: Tumour growth and cancer evolution
label: Systems biology and simulation · Chapter 19
number: "19"
subtitle: A tumour is evolution running inside a body. We model its growth as it slows against limited blood supply, watch fitter mutant clones sweep through the population, and simulate the hardest lesson in oncology, why a drug that works brilliantly for months so often fails, as a rare resistant clone, already present before treatment, is handed the empty field.
notebook: tumour_evolution.ipynb
time: About 3 hours
needs: Chapters 17–18 and prerequisite P12
prev: ../18-stochastic/index.html
prev_title: 18 · Noise and stochastic simulation
next: ../../cancer/20-cancer-genomics/index.html
next_title: 20 · Cancer genomics
---

Cancer is not one disease but a *process*: Darwinian evolution playing out among the cells of one body (prerequisite P12). Cells that mutate to grow faster, ignore stop signals, or survive a drug leave more descendants, so the tumour's composition shifts over time exactly as a species evolves. This chapter treats a tumour as a growing, mutating, competing population, and the payoff is a quantitative understanding of the central tragedy of cancer therapy: **resistance**.

:::eli5
A tumour starts from one rogue cell that keeps dividing. As it grows, its cells pick up random mutations, and any cell that happens to divide faster or survive better takes over, survival of the fittest, cell by cell. This is why cancer is so hard to cure: when you give a drug, you kill almost every cell, but if even one cell was lucky enough to already carry a resistance mutation, it now has the whole space to itself and regrows. The maths of this, how fast tumours grow, how mutations spread, and why resistance is almost inevitable, is what oncologists use to design smarter treatment schedules.
:::

## How tumours grow, and why they slow

A tiny tumour grows **exponentially**, every cell divides freely. But growth cannot stay exponential: cells run out of oxygen and nutrients as the tumour outstrips its blood supply. Two classic models add a ceiling $K$ (carrying capacity): **logistic** growth slows symmetrically, while **Gompertz** growth, which fits real tumours best, decelerates earlier and more gently.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

K, r, N0 = 1e9, 0.5, 1e5
t = np.linspace(0, 30, 300)
exp_ = N0 * np.exp(r * t)
logi = K / (1 + (K / N0 - 1) * np.exp(-r * t))
gomp = K * np.exp(np.log(N0 / K) * np.exp(-r * t))
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(t, exp_, color="#8aa0c8", lw=2, label="exponential (no limit)")
ax.plot(t, logi, color="#c2416b", lw=2, label="logistic")
ax.plot(t, gomp, color="#5b3a8c", lw=2, label="Gompertz (fits tumours)")
ax.axhline(K, color="0.6", ls="--"); ax.set_yscale("log"); ax.set_ylim(N0 / 2, 5 * K)
ax.set_xlabel("time (weeks)"); ax.set_ylabel("tumour cells (log)"); ax.legend(); ax.set_title("Growth laws: exponential start, then a ceiling")
save_fig("growth_laws"); plt.show()
```

![Figure 19-1. Three growth laws on a log axis. All start exponentially (straight on a log plot), but logistic and Gompertz bend over as they approach the carrying capacity K, while pure exponential growth runs off the top. Gompertz decelerates earliest, which is why measured tumour volumes usually follow it.](images/growth_laws.png)

The practical upshot: a tumour's **doubling time lengthens** as it grows. Early micro-tumours double in days; a large mass may take months. That slowdown is why screening (catching tumours small, in their fast but tiny phase) and anti-angiogenic drugs (attacking the blood supply that sets $K$) both matter.

```python
def gompertz(t, K, r, N0):
    return K * np.exp(np.log(N0 / K) * np.exp(-r * t))
rng = np.random.default_rng(0)
t_meas = np.linspace(2, 28, 12)
true = gompertz(t_meas, 1e9, 0.45, 1e5)
measured = true * rng.lognormal(0, 0.12, size=t_meas.size)      # noisy volume measurements
(Kf, rf, N0f), _ = curve_fit(gompertz, t_meas, measured, p0=[1e9, 0.4, 1e5], maxfev=10000)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.scatter(t_meas, measured, color="#c2416b", zorder=3, label="measured volume")
ax.plot(t, gompertz(t, Kf, rf, N0f), color="#5b3a8c", lw=2, label="fitted Gompertz")
ax.set_yscale("log"); ax.set_xlabel("time (weeks)"); ax.set_ylabel("tumour cells (log)"); ax.legend()
ax.set_title(f"Fitting a growth curve (K ≈ {Kf:.1e}, r ≈ {rf:.2f})")
save_fig("gompertz_fit"); plt.show()
R["Kfit"] = f"{Kf:.1e}"; R["rfit"] = f"{rf:.2f}"
```

![Figure 19-2. A Gompertz curve fitted to noisy tumour-volume measurements. Fitting growth curves to imaging data lets oncologists estimate growth rate and carrying capacity for an individual patient, numbers that feed directly into predicting response and timing therapy.](images/gompertz_fit.png)

## A tumour evolves: clones sweep

Zoom in: a tumour is a *population* of cells, and mutations make some divide faster. Model it as a **Wright–Fisher** population (chapter 5's idea, now of cancer cells): each generation, cells reproduce in proportion to fitness, and rare mutations found new, fitter **clones**. Plotting the clone frequencies over time gives the classic **Muller plot** of successive clonal sweeps, exactly the pattern read out of real tumour sequencing.

```python
rng = np.random.default_rng(1)
Npop, gens, mu = 300, 160, 0.015
labels = np.zeros(Npop, dtype=int)
fitness = {0: 1.0}; next_id = 1
history = []
for g in range(gens):
    w = np.array([fitness[c] for c in labels]); w = w / w.sum()
    labels = labels[rng.choice(Npop, Npop, p=w)]                 # selection + drift
    for i in range(Npop):
        if rng.random() < mu:                                    # a driver mutation
            fitness[next_id] = fitness[labels[i]] * (1 + rng.uniform(0.08, 0.35))
            labels[i] = next_id; next_id += 1
    history.append(np.bincount(labels, minlength=next_id).astype(float) / Npop)
freqs = np.zeros((gens, next_id))
for g, h in enumerate(history):
    freqs[g, :len(h)] = h
major = [c for c in range(next_id) if freqs[:, c].max() > 0.15]   # clones that got somewhere
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.stackplot(range(gens), *[freqs[:, c] for c in major], alpha=0.85)
ax.set_xlabel("generations"); ax.set_ylabel("fraction of tumour"); ax.set_ylim(0, 1)
ax.set_title("Clonal evolution: fitter subclones sweep the tumour")
save_fig("muller"); plt.show()
R["n_sweeps"] = len(major)
```

![Figure 19-3. A Muller plot of simulated clonal evolution. Each band is a clone; new fitter clones (new colours) appear and expand, driving earlier ones down, wave after wave of selective sweeps. Sequencing a real tumour at one moment captures a snapshot of this ongoing process, which is why tumours are genetically heterogeneous.](images/muller.png)

This heterogeneity is the enemy. Because many subclones coexist, a tumour is not one target but a moving population, and somewhere in it may already lurk a cell resistant to the very drug you are about to give.

## The tragedy of resistance

Here is the central result. Start a tumour with a dominant **sensitive** clone and a tiny **resistant** subclone (say 1 in 10,000 cells, from a resistance mutation that happened by chance before any treatment). Model each clone's logistic growth, and when the drug is on, kill sensitive cells fast while resistant cells grow on. The total burden plunges, a dramatic "response", then rebounds as the resistant clone, now unopposed, fills the space: **relapse**.

```python
def tumour_therapy(resistant_frac=1e-4, kill=1.2, treat_start=8, t_end=60):
    K = 1e9; g_s, g_r = 0.5, 0.45                     # growth rates (resistance often costs a little)
    def rhs(t, y):
        Ns, Nr = y; N = Ns + Nr; drug = t >= treat_start
        dNs = g_s * Ns * (1 - N / K) - (kill if drug else 0) * Ns
        dNr = g_r * Nr * (1 - N / K)
        return [dNs, dNr]
    N_init = 3e8
    sol = solve_ivp(rhs, [0, t_end], [N_init * (1 - resistant_frac), N_init * resistant_frac],
                    t_eval=np.linspace(0, t_end, 600), rtol=1e-8)
    return sol

sol = tumour_therapy()
Ns, Nr = sol.y; total = Ns + Nr
nadir = total.min(); relapse_t = sol.t[np.argmax((sol.t > 20) & (total > nadir * 10))] if (total > nadir * 10).any() else np.nan
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ax.axvspan(8, 60, color="#1f8a4c", alpha=0.08, label="drug on")
ax.plot(sol.t, total, color="black", lw=2.2, label="total burden")
ax.plot(sol.t, Ns, color="#c2416b", lw=1.6, label="sensitive clone")
ax.plot(sol.t, Nr, color="#5b3a8c", lw=1.6, label="resistant clone")
ax.set_yscale("log"); ax.set_ylim(1e3, 2e9)
ax.set_xlabel("time (weeks)"); ax.set_ylabel("cells (log)"); ax.legend(loc="lower right")
ax.set_title("Response, then relapse: the resistant clone inherits the tumour")
save_fig("resistance"); plt.show()
R["nadir"] = f"{nadir:.0e}"
```

![Figure 19-4. Tumour burden under therapy (drug on from the shaded region). The total (black) collapses as sensitive cells (pink) die, a textbook response, but the resistant clone (purple), untouched and now free of competition, expands to refill the tumour. The relapse was written into the population before the first dose.](images/resistance.png)

::playground animations/tumour_lab.html 660

The playground lets you run this experiment: set how much resistance is pre-existing, how hard the drug hits, and when to start, and watch whether you get a cure, a long remission, or a fast relapse. Then try the ideas below.

:::idea
Because a single hyper-effective drug selects relentlessly for the one clone it cannot kill, the counter-strategies all attack the *evolution* rather than just the cells. **Combination therapy**: hit with several drugs at once, so a cell must already carry *all* the resistance mutations, astronomically unlikely, which is why HIV and TB are treated with cocktails. **Adaptive therapy**: deliberately ease off the drug to keep some drug-sensitive cells alive, because they *compete* with the resistant clone and hold it in check, trading cure for long-term control. Both only make sense once you see the tumour as an evolving population, not a lump to be maximally poisoned.
:::

## Why maximum tolerated dose is not obviously right

The instinct, hit the tumour as hard as possible, is exactly what breeds resistance fastest: it clears the sensitive cells that were competitively suppressing the resistant ones. The resistance model makes this concrete, and it is an active area of clinical research. The same logic recurs everywhere evolution meets a selective pressure: antibiotic resistance in bacteria (the persisters of chapter 18), pesticide resistance, even retraining large models. Cancer is the version playing out, cell by cell, inside a patient.

## Summary

| Idea | One line |
|---|---|
| Growth laws | exponential start; logistic / Gompertz slow at capacity K |
| Gompertz | best fit to tumour volumes; doubling time lengthens with size |
| Clonal evolution | Wright–Fisher population; fitter clones sweep (Muller plot) |
| Heterogeneity | many subclones coexist; a tumour is a moving target |
| Pre-existing resistance | a rare resistant clone exists before treatment |
| Response then relapse | drug clears sensitive cells; resistant clone refills |
| Combination / adaptive therapy | attack the evolution, not just the cells |

:::check
1. Why does a tumour's doubling time get longer as it grows? *(Growth is Gompertz/logistic: cells compete for limited blood supply, so per-cell growth slows near the carrying capacity.)*
2. What does each band in a Muller plot represent, and what does a new band taking over mean? *(A clone; a fitter subclone sweeping through the population.)*
3. Where does the resistant clone that causes relapse usually come from, before or during treatment? *(Usually pre-existing: a rare mutation present before the drug, then selected for.)*
4. Why can hitting a tumour with the maximum dose of one drug backfire? *(It removes the sensitive cells that competitively suppress the resistant clone, handing it the field.)*
5. Why does combination therapy slow resistance so much? *(A cell must simultaneously carry resistance to every drug, which is vanishingly unlikely.)*
:::

:::exercise
Design a treatment that delays relapse. Using the therapy model, (a) confirm that a single maximum-dose drug gives a deep response but a fast relapse once a resistant clone exists. (b) Simulate a *second* drug that kills the resistant clone (add a kill term to $N_r$ when a second drug is on) and show that giving both together can drive the tumour to extinction, while giving them one after the other (sequentially) does not. (c) Explain, in terms of the surviving population after each strategy, why simultaneous beats sequential, and connect it to why TB and HIV are treated with multi-drug cocktails from day one.
:::

<details><summary>Solution sketch</summary>

```python
def two_drugs(mode, t_end=60):
    K = 1e9; g_s, g_r = 0.5, 0.45; k1, k2 = 1.2, 1.1
    def rhs(t, y):
        Ns, Nr = y; N = Ns + Nr
        if mode == "combo": d1 = d2 = t >= 8
        elif mode == "sequential": d1 = 8 <= t < 30; d2 = t >= 30   # drug A, then drug B
        else: d1 = t >= 8; d2 = False
        dNs = g_s * Ns * (1 - N / K) - (k1 if d1 else 0) * Ns
        dNr = g_r * Nr * (1 - N / K) - (k2 if d2 else 0) * Nr
        return [dNs, dNr]
    return solve_ivp(rhs, [0, t_end], [3e8 * (1 - 1e-4), 3e8 * 1e-4], t_eval=np.linspace(0, t_end, 600), rtol=1e-8)

for mode in ["single", "sequential", "combo"]:
    s = two_drugs(mode); final = (s.y[0] + s.y[1])[-1]
    print(f"{mode:11s}: final burden {final:.1e}")
```

A single drug leaves the resistant clone untouched, so relapse is guaranteed. Giving the two drugs *sequentially* lets the resistant clone expand to a large population during drug A's reign; by the time drug B arrives there are so many resistant cells that a doubly-resistant or escaped subpopulation can persist, and the tumour is never fully cleared. Giving them *simultaneously* means that at every moment a surviving cell must resist both drugs at once; since cells resistant to both are essentially absent at the start, the combined kill drives the whole population to extinction before such a cell can arise. This is precisely why TB and HIV, both fast-evolving, are treated with three- or four-drug cocktails from the first day rather than one drug at a time: never give evolution a single pressure it can solve with a single mutation.

</details>
