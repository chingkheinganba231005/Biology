---
title: Gene circuits as dynamical systems
label: Systems biology and simulation · Chapter 17
number: "17"
subtitle: Genes switch each other on and off, and the wiring diagram is a circuit that computes. We write those circuits as differential equations and watch them do remarkable things, a genetic toggle switch that remembers, a three-gene loop that oscillates like a clock, memory and rhythm emerging from nothing but production, decay and repression.
notebook: gene_circuits.ipynb
time: About 3 hours
needs: Prerequisites P4, P6 and some calculus
prev: ../../drug-discovery/16-pkpd/index.html
prev_title: 16 · Pharmacokinetics and dosing
next: ../18-stochastic/index.html
next_title: 18 · Noise and stochastic simulation
---

A cell is not a bag of chemicals; it is a **computer** whose program is written in gene regulation (prerequisite P6). Genes encode proteins, and proteins turn other genes on or off, so the genome wires itself into circuits: switches, timers, oscillators, logic gates. The astonishing thing is that you can write these circuits as a handful of differential equations and they *behave*, holding memories, keeping time, making decisions. This chapter builds two famous circuits from scratch and watches dynamics emerge.

:::eli5
Imagine a few light switches wired so that each one can flip the others. With the right wiring, two switches that each turn the other off will settle into one of two stable patterns and stay there, a memory. Wire three in a ring, each shutting off the next, and they can never settle, so they blink in an endless rhythm, a clock. Cells build exactly these circuits out of genes, and we can predict what they do with simple equations describing how fast each protein is made and how fast it decays. The same equations explain how a stem cell commits to a fate and how your body keeps a 24-hour clock.
:::

## The atom of a circuit: make and decay

Every node is one gene's protein, present at concentration $x$. Two things happen to it: it is **made** at some rate and it **decays** (or dilutes as the cell grows) at a rate proportional to how much is there. The simplest node:
$$\frac{dx}{dt} = \beta - \gamma x.$$
This relaxes to a steady state $x^* = \beta/\gamma$ with a timescale $1/\gamma$. That single response time, how fast a protein level can change, sets the speed of everything downstream.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.integrate import solve_ivp
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

beta, gamma = 4.0, 1.0
t = np.linspace(0, 6, 300)
fig, ax = plt.subplots(figsize=(7, 3.6))
for x0 in [0, 2, 6, 8]:
    x = beta / gamma + (x0 - beta / gamma) * np.exp(-gamma * t)
    ax.plot(t, x, lw=2)
ax.axhline(beta / gamma, color="#c2416b", ls="--", label=f"steady state β/γ = {beta/gamma:.0f}")
ax.set_xlabel("time"); ax.set_ylabel("protein level x"); ax.legend(); ax.set_title("Make and decay: every start relaxes to β/γ")
save_fig("decay"); plt.show()
```

![Figure 17-1. A single gene's protein, from several starting levels, all relax to the same steady state β/γ with response time 1/γ. Overshoot or undershoot, the level always slides to the balance of production and decay. This exponential approach is the building block of every circuit below.](images/decay.png)

## Regulation: the Hill function

Genes do not make protein at a constant rate, their rate depends on **regulator** proteins. A repressor $R$ throttles production in a cooperative, switch-like way captured by the **Hill function** (the same saturating binding of chapter 16):
$$\text{production} = \frac{\beta}{1 + (R/K)^{n}}.$$
At low $R$ production is full; past the threshold $K$ it shuts off; the **Hill coefficient** $n$ sets how sharp the switch is. That sharpness is what lets genetic circuits make crisp decisions instead of mushy ones.

```python
R_axis = np.linspace(0, 4, 400); K = 1.0
fig, ax = plt.subplots(figsize=(7, 3.6))
for n, c in [(1, "#8aa0c8"), (2, "#5b3a8c"), (4, "#c2416b"), (8, "#1f8a4c")]:
    ax.plot(R_axis, 1 / (1 + (R_axis / K) ** n), color=c, lw=2, label=f"n = {n}")
ax.axvline(K, color="0.6", ls="--"); ax.text(K + 0.05, 0.9, "threshold K")
ax.set_xlabel("repressor level R"); ax.set_ylabel("relative production"); ax.legend(); ax.set_title("Repression Hill function: higher n = sharper switch")
save_fig("hill"); plt.show()
```

![Figure 17-2. Repression as a function of repressor level, for several Hill coefficients. A high n gives a near-digital on/off switch at the threshold K. Cooperative repression (n > 1) is what makes the toggle switch below genuinely bistable rather than gradual.](images/hill.png)

## The toggle switch: a cell that remembers

Wire two genes so each **represses the other**. Each wants to be ON only when the other is OFF, so the circuit cannot sit in the middle: it falls to one of two stable states (A-high/B-low or B-high/A-low). That is **bistability**, the molecular basis of cellular memory and fate decisions. The equations (scaling $\gamma=K=1$):
$$\frac{du}{dt} = \frac{\beta}{1 + v^{\,n}} - u, \qquad \frac{dv}{dt} = \frac{\beta}{1 + u^{\,n}} - v.$$

```python
beta, n = 4.0, 3.0
def toggle(t, y):
    u, v = y
    return [beta / (1 + v ** n) - u, beta / (1 + u ** n) - v]

# phase portrait: vector field, nullclines, and trajectories to the two stable states
g = np.linspace(0.01, 4.2, 24); U, V = np.meshgrid(g, g)
dU = beta / (1 + V ** n) - U; dV = beta / (1 + U ** n) - V
fig, ax = plt.subplots(figsize=(6.2, 6))
ax.streamplot(U, V, dU, dV, color="0.8", density=1.1, linewidth=0.7, arrowsize=0.8)
uu = np.linspace(0.01, 4.2, 400)
ax.plot(beta / (1 + uu ** n), uu, color="#5b3a8c", lw=2, label="du/dt = 0 nullcline")   # u-nullcline: u=β/(1+v^n)
ax.plot(uu, beta / (1 + uu ** n), color="#c2416b", lw=2, label="dv/dt = 0 nullcline")
for y0 in [(0.3, 0.2), (0.2, 0.3), (3, 2.5), (2.5, 3), (1.3, 1.25), (1.25, 1.3)]:
    sol = solve_ivp(toggle, [0, 30], y0, t_eval=np.linspace(0, 30, 300))
    ax.plot(sol.y[0], sol.y[1], color="#1f8a4c", lw=1, alpha=0.8)
    ax.scatter(sol.y[0, -1], sol.y[1, -1], color="black", s=25, zorder=4)
ax.set_xlabel("protein U"); ax.set_ylabel("protein V"); ax.legend(fontsize=9); ax.set_title("Toggle switch: two stable states (memory)")
save_fig("toggle"); plt.show()
# the two stable states
s_hi = solve_ivp(toggle, [0, 50], (3, 0.2)).y[:, -1]
R["state_hi"] = f"({s_hi[0]:.1f}, {s_hi[1]:.1f})"
```

![Figure 17-3. Phase portrait of the toggle switch. The nullclines cross three times: two stable states (top-left and bottom-right, where trajectories end as black dots) and an unstable saddle in the middle. Grey streamlines show flow; every starting point is swept to one of the two corners. Which corner it reaches is the circuit's one-bit memory.](images/toggle.png)

The nullclines cross three times, two stable fixed points and one unstable saddle between them. Start anywhere and the dynamics sweep you to a corner, say {{state_hi}}, and you stay: the switch *remembers*. A transient push (a signal) can flip it, and it holds the new state after the signal is gone. This is exactly how a cell commits irreversibly to a fate, and how synthetic biologists built the first engineered genetic memory (Gardner, Cantor & Collins, 2000).

::playground animations/circuits_lab.html 660

The playground's first tab is this phase plane, click anywhere to drop a cell and watch it flow to one of the two states, and slide the strength β to see the two states merge into one.

## Bistability needs cooperativity

The two states only exist if repression is sharp enough. Lower the Hill coefficient toward $n=1$ and the circuit loses its bistability: the nullclines cross only once and the switch becomes a single mushy middle state. Cooperativity is not a detail; it is what makes memory possible.

```python
fig, ax = plt.subplots(figsize=(7.2, 4))
uu = np.linspace(0.01, 4.5, 500)
for n_, c in [(1.0, "#8aa0c8"), (1.6, "#c2416b"), (3.0, "#5b3a8c")]:
    # count crossings of the symmetric map u = beta/(1+(beta/(1+u^n))^n)
    f = beta / (1 + (beta / (1 + uu ** n_)) ** n_)
    ax.plot(uu, f - uu, color=c, lw=2, label=f"n = {n_}")
ax.axhline(0, color="0.6", lw=0.8)
ax.set_xlabel("protein U"); ax.set_ylabel("net drive (zeros = steady states)"); ax.legend(); ax.set_title("Only sharp repression (high n) gives three steady states")
save_fig("bistab"); plt.show()
```

![Figure 17-4. The number of times each curve crosses zero is the number of steady states. With a sharp switch (n = 3, purple) there are three crossings (two stable, one unstable): bistable. With weak cooperativity (n = 1, grey) there is a single crossing: one state, no memory. Memory appears only past a critical sharpness, a bifurcation.](images/bistab.png)

## The repressilator: a genetic clock

Now wire **three** genes in a ring, each repressing the next: 1 ⊣ 2 ⊣ 3 ⊣ 1. There is no consistent stable pattern (it is a logical contradiction, like three people each refusing to sit until the next sits), so the levels chase each other forever: **sustained oscillations**. This is the repressilator, famously built in living *E. coli* by Elowitz and Leibler (2000), a landmark of synthetic biology.

```python
beta_r, n_r = 12.0, 3.0
def repressilator(t, x):
    x1, x2, x3 = x
    return [beta_r / (1 + x3 ** n_r) - x1,
            beta_r / (1 + x1 ** n_r) - x2,
            beta_r / (1 + x2 ** n_r) - x3]

sol = solve_ivp(repressilator, [0, 60], [1.0, 1.2, 1.1], t_eval=np.linspace(0, 60, 2000), rtol=1e-8)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for i, c in enumerate(["#5b3a8c", "#c2416b", "#1f8a4c"]):
    a1.plot(sol.t, sol.y[i], color=c, lw=1.8, label=f"gene {i+1}")
a1.set_xlabel("time"); a1.set_ylabel("protein level"); a1.legend(); a1.set_title("Repressilator: a three-gene clock")
a2.plot(sol.y[0], sol.y[1], color="#5b3a8c", lw=1)       # limit cycle (projection)
a2.set_xlabel("gene 1"); a2.set_ylabel("gene 2"); a2.set_title("A limit cycle in state space")
save_fig("repressilator"); plt.show()
# measure the period from peaks of gene 1 in the later (settled) part
late = sol.t > 20; x1 = sol.y[0][late]; tt = sol.t[late]
peaks = tt[1:-1][(x1[1:-1] > x1[:-2]) & (x1[1:-1] > x1[2:]) & (x1[1:-1] > np.median(x1))]
period = np.median(np.diff(peaks)) if len(peaks) > 1 else float("nan")
R["period"] = f"{period:.1f}"
print(f"oscillation period ≈ {period:.1f} time units")
```

![Figure 17-5. Left: the three genes oscillate, each peaking in turn as it represses the next, a clock with no pacemaker. Right: in state space the trajectory settles onto a closed loop (a limit cycle), the mathematical signature of a self-sustaining oscillation: perturb it and it returns to the same rhythm.](images/repressilator.png)

The oscillation settles to a period of about {{period}} time units and, crucially, onto a **limit cycle**: a closed loop the system returns to even after a kick. That robustness is why it works as a clock. The same ring-of-repressors motif, with extra feedback for temperature-compensation, is the core of the circadian clock keeping your own 24-hour rhythm.

:::idea
Two ingredients make a genetic oscillator: **negative feedback** (the loop must ultimately repress itself) and **delay** (enough steps, or slow enough steps, that the feedback arrives late). Two genes repressing each other have negative feedback but too little delay, so they settle (that is the toggle switch). Three give enough delay to overshoot endlessly. This is a completely general principle: thermostats hunting around a setpoint, predator–prey cycles, and electronic ring oscillators all oscillate for exactly this reason, negative feedback plus delay.
:::

## Why this matters

These toy circuits are the alphabet of real regulation. **Bistable switches** drive irreversible decisions, cell-cycle commitment, stem-cell differentiation, the lysis/lysogeny choice of a virus. **Oscillators** run the cell cycle, circadian rhythms, and the segmentation clock that lays out your vertebrae. Reading a regulatory network as a dynamical system, rather than a static wiring diagram, is what turns "gene A represses gene B" into a prediction of what the cell will actually *do*, and it is the foundation of synthetic biology, where people now design and build such circuits on purpose.

## Summary

| Idea | One line |
|---|---|
| Make-and-decay | $dx/dt=\beta-\gamma x$; relaxes to β/γ with time 1/γ |
| Hill function | cooperative regulation; n sets switch sharpness |
| Toggle switch | mutual repression → two stable states → memory |
| Bistability | needs cooperativity (high n); appears via a bifurcation |
| Phase portrait | nullclines and flow reveal fixed points and stability |
| Repressilator | ring of three repressors → sustained oscillation |
| Limit cycle | a closed orbit the system returns to; a robust clock |
| Feedback + delay | the universal recipe for oscillation |

:::check
1. In $dx/dt=\beta-\gamma x$, what sets the steady state, and what sets how fast it is reached? *(Steady state β/γ; speed is 1/γ, the decay/dilution rate.)*
2. Why must the toggle switch be built from cooperative (n > 1) repression? *(Only a sharp enough switch makes the nullclines cross three times, giving two stable states; weak repression leaves one middle state.)*
3. What does a saddle point between the two stable states represent biologically? *(The unstable tipping threshold separating the two fates.)*
4. Why do two mutually repressing genes settle but three oscillate? *(Two have feedback but too little delay and settle; three add enough delay to overshoot forever.)*
5. What feature in state space tells you an oscillation is self-sustaining and robust? *(A limit cycle, a closed orbit the system returns to after a perturbation.)*
:::

:::exercise
Flip the switch with a signal. (a) Add an external input to the toggle switch that temporarily boosts production of U (add a term that is on for $0<t<2$ then off). Start the cell in the V-high state and show that a strong enough, long enough pulse flips it permanently to the U-high state, while a weak pulse does not. (b) Find roughly the threshold pulse strength. (c) Explain, using the phase portrait, why the flip is *permanent* after the pulse ends, and relate this to how a transient developmental signal can commit a cell to a fate for the rest of its life.
:::

<details><summary>Solution sketch</summary>

```python
def toggle_pulse(t, y, amp):
    u, v = y
    inp = amp if 0 < t < 2 else 0.0
    return [beta / (1 + v ** n) - u + inp, beta / (1 + u ** n) - v]

start = (0.2, 3.0)                                  # V-high state
for amp in [1.0, 3.0, 6.0]:
    sol = solve_ivp(lambda t, y: toggle_pulse(t, y, amp), [0, 40], start, t_eval=np.linspace(0, 40, 400))
    print(f"pulse {amp}: final (U,V) = ({sol.y[0,-1]:.1f}, {sol.y[1,-1]:.1f})")
```

A weak pulse nudges U up briefly, but when it ends the cell is still inside the V-high basin of attraction and slides back, no lasting change. A strong enough pulse pushes the state *across the saddle* into the U-high basin; once there, the switch's own feedback holds it, so after the signal is gone it stays U-high forever. The pulse did not need to be maintained, it only had to cross the threshold once. This is precisely how a fleeting signal in development (a passing morphogen, a brief exposure) can commit a cell irreversibly: the switch converts a transient input into a permanent decision, which is what makes differentiation stick.

</details>
