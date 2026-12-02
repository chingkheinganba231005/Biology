---
title: Noise and stochastic simulation
label: Systems biology and simulation · Chapter 18
number: "18"
subtitle: The differential equations of chapter 17 assume smooth, averaged quantities, but a cell often has only a handful of copies of a molecule, and chemistry with few molecules is random. We build the Gillespie algorithm from scratch to simulate that randomness exactly, watch identical genes give different answers, and see why noise is sometimes a bug and sometimes the whole point.
notebook: stochastic.ipynb
time: About 3 hours
needs: Chapter 17 and basic probability
prev: ../17-gene-circuits/index.html
prev_title: 17 · Gene circuits
next: ../19-tumour-evolution/index.html
next_title: 19 · Tumour growth and evolution
---

Chapter 17's differential equations quietly assumed concentrations are smooth real numbers. But a gene might be transcribed by a *single* molecule of RNA polymerase, and a cell might hold ten copies of a protein, not ten thousand. When molecule counts are small, the exact moment each reaction fires is **random**, and that randomness, *noise*, is not a nuisance to be averaged away: it makes genetically identical cells behave differently, and cells exploit it. This chapter simulates chemistry one random reaction at a time.

:::eli5
If you flip ten thousand coins, you get very close to 50% heads every time, the average is reliable. Flip ten coins and you might get 3 or 8 heads, wildly variable. A cell making a protein is flipping few coins, so the amount it ends up with jumps around from cell to cell even when the cells are identical. We simulate this by rolling dice for *when* the next reaction happens and *which* one it is, the Gillespie algorithm, and watch a population of identical cells scatter into a whole distribution of outcomes. Sometimes that scatter is a problem; sometimes it is how a few cells survive an antibiotic that kills the rest.
:::

## Why averages are not enough

A gene making protein at rate $k$ and degrading it at rate $\gamma$ per molecule has the deterministic steady state $n^* = k/\gamma$ from chapter 17. But that is an *average*. The actual count fluctuates, and the relative size of those fluctuations grows as the numbers shrink: the **coefficient of variation** (noise/mean) scales like $1/\sqrt{n^*}$. Ten thousand molecules are smooth; ten are chaos.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

means = np.array([5, 10, 25, 50, 100, 500, 2000])
cv = 1 / np.sqrt(means)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(means, 100 * cv, "o-", color="#5b3a8c")
ax.set_xscale("log"); ax.set_xlabel("average molecule count"); ax.set_ylabel("noise (CV, %)")
ax.set_title("Fewer molecules, more relative noise (CV ≈ 1/√n)")
save_fig("cv_scaling"); plt.show()
```

![Figure 18-1. The coefficient of variation (relative noise) against the average molecule count, from the ideal Poisson relation CV = 1/√n. At 10 molecules the noise is over 30%; at 2000 it is barely 2%. This is why low-abundance regulators, transcription factors present in tens of copies, are the noisy, interesting ones.](images/cv_scaling.png)

## The Gillespie algorithm: exact randomness

To simulate noise *exactly* (not approximately) we use the **Gillespie Stochastic Simulation Algorithm** (SSA). The insight: with reactions firing independently and randomly, two questions have clean answers at any instant. (1) *When* does the next reaction fire? The total event rate is $a_0=\sum_i a_i$ (sum of all reaction **propensities**), and the waiting time is exponential with mean $1/a_0$. (2) *Which* reaction fires? Reaction $i$ with probability $a_i/a_0$. Repeat, and you draw an exact sample trajectory of the random chemistry.

```python
def gillespie(x0, reactions, t_max, rng):
    """reactions: list of (propensity(x) -> rate, state-change vector). Returns event times and states."""
    x = np.array(x0, float); t = 0.0
    ts, xs = [0.0], [x.copy()]
    while t < t_max:
        a = np.array([prop(x) for prop, _ in reactions])
        a0 = a.sum()
        if a0 <= 0:
            break
        t += rng.exponential(1 / a0)                 # (1) when: exponential waiting time
        idx = np.searchsorted(np.cumsum(a), rng.random() * a0)   # (2) which: pick by propensity
        x = x + reactions[idx][1]
        ts.append(t); xs.append(x.copy())
    return np.array(ts), np.array(xs)
```

That is the whole engine. Every stochastic model in this chapter is just a choice of reactions fed to these ten lines.

## A noisy gene: birth and death

The simplest gene: protein is **made** at constant rate $k$ and each molecule **degrades** at rate $\gamma$. Two reactions. We run several identical cells and overlay the deterministic average.

```python
k, gamma = 20.0, 1.0
reactions = [(lambda x: k, np.array([1.0])),          # birth:  n -> n+1 at rate k
             (lambda x: gamma * x[0], np.array([-1.0]))]  # death: n -> n-1 at rate γn
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(8.5, 4))
for _ in range(6):
    ts, xs = gillespie([0], reactions, 12, rng)
    ax.step(ts, xs[:, 0], where="post", lw=1, alpha=0.8)
tt = np.linspace(0, 12, 200)
ax.plot(tt, (k / gamma) * (1 - np.exp(-gamma * tt)), "k--", lw=2, label="deterministic mean")
ax.axhline(k / gamma, color="0.6", lw=0.8)
ax.set_xlabel("time"); ax.set_ylabel("protein count"); ax.legend(); ax.set_title("Six identical cells: same rules, different trajectories")
save_fig("birthdeath"); plt.show()
```

![Figure 18-2. Six runs of the same birth–death gene (coloured steps) around the deterministic mean (dashed). Each cell follows the smooth average only loosely, jittering by several molecules. The steps are individual birth and death events: this is chemistry as it actually happens, one reaction at a time.](images/birthdeath.png)

## The steady-state distribution is Poisson

Let the gene run and record its count at many times: the spread of values is a **distribution**. For simple birth–death it is exactly **Poisson** with mean $k/\gamma$, so its variance equals its mean (the **Fano factor**, variance/mean, is 1). This is the baseline "irreducible" noise of making molecules one at a time.

```python
def gillespie_sample(x0, reactions, t_grid, rng):
    x = np.array(x0, float); t = 0.0; out = np.zeros(len(t_grid)); gi = 0
    while gi < len(t_grid):
        a = np.array([prop(x) for prop, _ in reactions]); a0 = a.sum()
        t += rng.exponential(1 / a0) if a0 > 0 else (t_grid[-1] + 1)
        while gi < len(t_grid) and t_grid[gi] <= t:
            out[gi] = x[0]; gi += 1
        if a0 > 0:
            x = x + reactions[np.searchsorted(np.cumsum(a), rng.random() * a0)][1]
    return out

grid = np.arange(20, 1020, 0.4)
samples = gillespie_sample([20], reactions, grid, np.random.default_rng(1))
fano = samples.var() / samples.mean()
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.arange(samples.min(), samples.max() + 2) - 0.5
ax.hist(samples, bins=bins, density=True, color="#5b3a8c", alpha=0.8, label="Gillespie")
xk = np.arange(0, 45)
ax.plot(xk, stats.poisson.pmf(xk, k / gamma), "o-", color="#c2416b", ms=4, label=f"Poisson(mean {k/gamma:.0f})")
ax.set_xlabel("protein count"); ax.set_ylabel("probability"); ax.legend()
ax.set_title(f"Steady-state distribution is Poisson (Fano = {fano:.2f})")
save_fig("poisson"); plt.show()
R["fano_bd"] = f"{fano:.2f}"; R["cv_bd"] = f"{100*samples.std()/samples.mean():.0f}"
```

![Figure 18-3. The distribution of protein counts for the birth–death gene, matching Poisson almost exactly (Fano factor ≈ 1). Even with a mean of 20, counts range from about 8 to 35, a relative spread of roughly a quarter. This is the floor of gene-expression noise; real genes are usually noisier.](images/poisson.png)

The simulated Fano factor is {{fano_bd}} (Poisson predicts exactly 1), and the relative spread is about {{cv_bd}}%, matching $1/\sqrt{20}$. This is the *minimum* noise; real genes add more.

::playground animations/noise_lab.html 660

The playground runs this simulator live: slide the production and degradation rates to change the mean, and watch the distribution widen (in relative terms) as the mean drops. Flip on **bursting** to see the distribution blow past Poisson.

## Transcriptional bursting: real genes are noisier

Real genes are usually *not* simply Poisson, because the promoter flickers between an **OFF** and an **ON** state. While ON it fires a quick **burst** of transcripts; while OFF, nothing. The result is bursty production and a much wider, heavier-tailed distribution, Fano factor well above 1. We add two promoter-switching reactions.

```python
# state = [gene_on (0/1), mRNA].  Promoter switches off<->on; transcribes only when on.
k_on, k_off, k_tx, g_m = 0.6, 3.0, 40.0, 1.0
burst_rx = [
    (lambda x: k_on * (1 - x[0]), np.array([1.0, 0.0])),    # OFF -> ON
    (lambda x: k_off * x[0],       np.array([-1.0, 0.0])),  # ON -> OFF
    (lambda x: k_tx * x[0],        np.array([0.0, 1.0])),   # transcribe (only when ON)
    (lambda x: g_m * x[1],         np.array([0.0, -1.0])),  # mRNA decay
]
rng = np.random.default_rng(2)
ts, xs = gillespie([0, 0], burst_rx, 40, rng)
bgrid = np.arange(20, 1020, 0.4)
# sample mRNA at steady state
def sample_m(rng):
    x = np.array([0.0, 0.0]); t = 0.0; out = np.zeros(len(bgrid)); gi = 0
    while gi < len(bgrid):
        a = np.array([p(x) for p, _ in burst_rx]); a0 = a.sum()
        t += rng.exponential(1 / a0)
        while gi < len(bgrid) and bgrid[gi] <= t: out[gi] = x[1]; gi += 1
        x = x + burst_rx[np.searchsorted(np.cumsum(a), rng.random() * a0)][1]
    return out
msamp = sample_m(np.random.default_rng(3))
fano_b = msamp.var() / msamp.mean()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.step(ts, xs[:, 1], where="post", color="#5b3a8c", lw=1)
a1.set_xlabel("time"); a1.set_ylabel("mRNA count"); a1.set_title("Bursty expression: quiet, then a spike")
a2.hist(msamp, bins=30, density=True, color="#5b3a8c", alpha=0.8)
a2.axvline(msamp.mean(), color="#c2416b", ls="--", label=f"mean {msamp.mean():.0f}")
a2.set_xlabel("mRNA count"); a2.set_ylabel("probability"); a2.legend()
a2.set_title(f"Wide, skewed distribution (Fano = {fano_b:.1f})")
save_fig("bursting"); plt.show()
R["fano_burst"] = f"{fano_b:.1f}"
```

![Figure 18-4. Left: with a flickering promoter, transcripts arrive in bursts, long silences punctuated by spikes, not the gentle jitter of simple birth–death. Right: the resulting distribution is broad and right-skewed, with a Fano factor far above 1. Most single-cell mRNA data look like this; bursting is the rule, not the exception.](images/bursting.png)

The bursty gene has Fano factor {{fano_burst}}, many times the Poisson value, because each promoter-ON episode dumps a whole burst of transcripts at once. Single-molecule experiments confirm that most genes burst, which is why two sister cells can differ several-fold in a protein level despite identical DNA and environment.

## Noise is sometimes the point

:::idea
Cells cannot escape noise, so evolution often *uses* it. **Bet-hedging**: in a clonal bacterial population, noise pushes a tiny fraction into a dormant "persister" state. When an antibiotic hits, the growing majority die but the persisters survive and later revive, a stochastic insurance policy, and a major reason infections relapse (connecting to the pharmacology of chapter 16). Other examples: noise lets genetically identical cells adopt different fates to diversify a tissue, and it can push a bistable switch (chapter 17) across its threshold spontaneously. Noise is not merely tolerated; it is a resource that deterministic models cannot even represent.
:::

## When can you ignore the noise?

The deterministic ODEs of chapter 17 are the large-number limit of the Gillespie simulation: as molecule counts grow, the relative noise $\sim 1/\sqrt{n}$ vanishes and the stochastic trajectory hugs the smooth solution. So use ODEs for abundant species (metabolites, housekeeping proteins in thousands of copies) and the SSA when counts are small (a few transcription factors, a single promoter, a handful of mRNAs), or whenever the *variability between cells* is itself the thing you care about. Knowing which regime you are in is half of modelling biology well.

## Summary

| Idea | One line |
|---|---|
| Why noise | few molecules ⇒ random timing; CV ≈ 1/√n |
| Gillespie SSA | exact simulation: exponential waiting time, pick reaction by propensity |
| Birth–death | constant production, per-molecule decay; mean k/γ |
| Poisson floor | simple expression gives Fano = 1 (variance = mean) |
| Transcriptional bursting | flickering promoter ⇒ bursts, Fano ≫ 1 |
| Noise as resource | bet-hedging, persisters, fate diversification |
| ODE limit | deterministic models are the large-count limit of the SSA |

:::check
1. Why is relative noise larger for a protein present in 10 copies than 10,000? *(CV scales as 1/√n, so fewer molecules means proportionally bigger fluctuations.)*
2. In the Gillespie algorithm, what two random choices are made at each step? *(When the next reaction fires, exponential with mean 1/a₀; and which reaction, with probability aᵢ/a₀.)*
3. What is the Fano factor of a simple birth–death gene, and what does a value far above it indicate? *(1, Poisson; a much larger value indicates bursting or other extra noise.)*
4. Why does a two-state (bursting) promoter widen the distribution? *(Each ON episode releases a burst of transcripts at once, adding variance beyond the Poisson floor.)*
5. Give one way a cell turns noise to its advantage. *(Bet-hedging: a noisy minority enters a persister/dormant state and survives stress that kills the majority.)*
:::

:::exercise
Measure how bursting depends on burst size. The mean burst size (transcripts per ON episode) is roughly $k_{tx}/k_{off}$. (a) Keeping the *mean* mRNA level fixed, make the gene burstier by lowering $k_{off}$ and $k_{on}$ together (rarer but bigger bursts) and compute the Fano factor for several burst sizes. (b) Plot Fano factor against mean burst size. (c) You should find Fano ≈ 1 + burst size. Explain in words why bigger, rarer bursts mean more noise even at the same average expression, and what that implies for a cell that needs a *precise* protein level.
:::

<details><summary>Solution sketch</summary>

```python
def fano_for(k_on, k_off, k_tx, g_m=1.0, seed=0):
    rx = [(lambda x: k_on * (1 - x[0]), np.array([1.0, 0.0])),
          (lambda x: k_off * x[0], np.array([-1.0, 0.0])),
          (lambda x: k_tx * x[0], np.array([0.0, 1.0])),
          (lambda x: g_m * x[1], np.array([0.0, -1.0]))]
    grid = np.arange(30, 1030, 0.4); x = np.array([0.0, 0.0]); t = 0.0; out = np.zeros(len(grid)); gi = 0
    rng = np.random.default_rng(seed)
    while gi < len(grid):
        a = np.array([p(x) for p, _ in rx]); a0 = a.sum(); t += rng.exponential(1 / a0)
        while gi < len(grid) and grid[gi] <= t: out[gi] = x[1]; gi += 1
        x = x + rx[np.searchsorted(np.cumsum(a), rng.random() * a0)][1]
    return out.mean(), out.var() / out.mean()

burst_sizes, fanos = [], []
for k_off in [20, 10, 5, 2.5, 1.5]:
    k_tx = 4 * k_off                      # keep burst frequency*size (mean) ~ constant
    k_on = 0.6
    m, f = fano_for(k_on, k_off, k_tx)
    burst_sizes.append(k_tx / k_off); fanos.append(f)
print(list(zip(burst_sizes, [round(f, 1) for f in fanos])))
```

Fano factor rises roughly as 1 + (burst size): bigger bursts give more noise even when the average is unchanged. Intuitively, if a gene delivers its transcripts in a few large dumps rather than a steady drizzle, the count lurches up with each dump and decays between, so it spends little time near the mean, variance is large. A cell that needs a *precise* level (say a crucial dosage-sensitive regulator) should therefore express it in small frequent bursts (low burst size, near-Poisson), while a cell that benefits from variability can crank up the burst size to diversify its population. This is a knob evolution actually tunes, and it is invisible to a deterministic model, which sees only the mean.

</details>
