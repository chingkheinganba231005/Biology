---
title: Pharmacokinetics and dosing
label: Structure and drug discovery · Chapter 16
number: "16"
subtitle: A molecule that binds beautifully in chapter 15 still fails if it is cleared in minutes or builds up to toxic levels. Pharmacokinetics is the maths of a drug's journey through the body. We derive the compartment models as differential equations, read half-life and clearance off a curve, and design a dosing schedule that stays inside the therapeutic window.
notebook: pkpd.ipynb
time: About 3 hours
needs: Chapter 15 and prerequisite P13
prev: ../15-docking/index.html
prev_title: 15 · Docking and binding
next: ../../systems/17-gene-circuits/index.html
next_title: 17 · Gene circuits
---

Chapters 11–15 asked whether a molecule *binds*. This chapter asks the question that kills most drug candidates anyway: once swallowed, does enough of it reach the target, for long enough, without ever getting dangerously high? That is **pharmacokinetics** (PK), "what the body does to the drug", and it is pure differential equations (prerequisite P13). We build the standard models from scratch, read the numbers clinicians actually use off the curves, and end by *designing a dose*, the real output of all this machinery.

:::eli5
Swallow a pill and the drug level in your blood rises as it is absorbed, then falls as your liver and kidneys clear it. Pharmacokinetics is the simple maths of that rise and fall. It tells you how big a dose to take and how often, so the level stays high enough to work but never high enough to harm. Take it too rarely and it dips below useful between doses; too often and it piles up. The sweet spot in between is the whole game, and it is governed by two numbers: how fast your body clears the drug, and how much of your body it spreads into.
:::

## The one-compartment model: a leaky bucket

The simplest useful picture treats the body as a single well-mixed **compartment** (a bucket) of volume $V_d$. Inject a dose $D$ straight into the blood and it instantly reaches concentration $C_0 = D/V_d$. The body then clears it at a rate proportional to how much is there, first-order elimination:
$$\frac{dC}{dt} = -k_e\, C \quad\Rightarrow\quad C(t) = \frac{D}{V_d}\,e^{-k_e t}.$$
Proportional clearance is the key assumption: twice the concentration, twice the removal rate (the liver enzymes are far from saturated). It makes the decay a clean exponential.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

D, Vd, ke = 500.0, 35.0, 0.12          # dose 500 mg, Vd 35 L, elimination rate 0.12 / h
t = np.linspace(0, 48, 600)
C = (D / Vd) * np.exp(-ke * t)
half_life = np.log(2) / ke

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.plot(t, C, color="#5b3a8c", lw=2)
a1.axhline(C[0] / 2, color="#c2416b", ls="--"); a1.axvline(half_life, color="#c2416b", ls="--")
a1.annotate(f"half-life = {half_life:.1f} h", (half_life, C[0] / 2), xytext=(half_life + 2, C[0] / 2 + 1))
a1.set_xlabel("time (h)"); a1.set_ylabel("concentration (mg/L)"); a1.set_title("IV dose: exponential decay")
a2.semilogy(t, C, color="#5b3a8c", lw=2)                   # log scale -> straight line
a2.set_xlabel("time (h)"); a2.set_ylabel("concentration (mg/L, log)"); a2.set_title("Same data, log scale: a straight line")
save_fig("onecomp"); plt.show()
print(f"C0 = {C[0]:.1f} mg/L, half-life = {half_life:.1f} h")
R["half_life"] = f"{half_life:.1f}"; R["c0"] = f"{C[0]:.1f}"
```

![Figure 16-1. An intravenous dose in the one-compartment model. Left: concentration falls exponentially, halving every half-life. Right: on a log axis the same curve is a straight line, the signature of first-order elimination and the way PK data are usually read.](images/onecomp.png)

The **half-life** $t_{1/2} = \ln 2 / k_e$ is the time to fall by half, here {{half_life}} hours, and it is the single most quoted PK number because it sets how often you must dose. The log-linear plot is diagnostic: if the data bend instead of running straight, one compartment is too simple (the drug is also distributing into tissues, a second compartment).

:::idea
Two numbers fully describe this model, and they are physically separate. **Clearance** $CL = k_e V_d$ is the volume of blood fully cleared per hour, set by how hard your liver and kidneys work. **Volume of distribution** $V_d$ is the apparent volume the drug spreads into, set by how much it hides in fat and tissue (a very fat-soluble drug has a huge $V_d$, far bigger than the body, because little stays in blood). Half-life is their *ratio*, $t_{1/2} = \ln 2\, V_d / CL$: a drug can have a long half-life either because clearance is slow or because the volume is enormous. Confusing the two leads to real dosing errors.
:::

## Taking it by mouth: absorption and the peak

A swallowed drug is not injected; it trickles in from the gut at a first-order **absorption** rate $k_a$. Now there are two compartments, gut amount $A$ and blood concentration $C$:
$$\frac{dA}{dt} = -k_a A, \qquad \frac{dC}{dt} = \frac{k_a A}{V_d} - k_e C.$$
The blood level now *rises* (absorption winning) then *falls* (elimination winning), peaking at $t_{\max}$ when the two balance. We integrate the system with a from-scratch RK4 solver so every later simulation reuses it.

```python
def rk4_step(f, y, dt):
    k1 = f(y); k2 = f(y + dt / 2 * k1); k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def simulate(dose, tau, n_doses, ka, ke, Vd, F=1.0, t_end=72, dt=0.02, loading=None):
    """First-order absorption + elimination, repeated oral doses. Returns time, concentration."""
    n = int(t_end / dt)
    dose_steps = {int(round(i * tau / dt)): (loading if (i == 0 and loading) else dose) for i in range(n_doses)}
    y = np.array([0.0, 0.0])                       # [gut amount, blood concentration]
    rhs = lambda y: np.array([-ka * y[0], ka * y[0] / Vd - ke * y[1]])
    ts, Cs = np.empty(n), np.empty(n)
    for i in range(n):
        if i in dose_steps:
            y = y.copy(); y[0] += F * dose_steps[i]  # add absorbed fraction F of the dose to the gut
        ts[i] = i * dt; Cs[i] = y[1]
        y = rk4_step(rhs, y, dt)
    return ts, Cs

ka = 1.1                                           # absorption rate (fast: peak in a couple of hours)
ts, Cs = simulate(500, 24, 1, ka, ke, Vd)          # a single oral dose
tmax = ts[np.argmax(Cs)]; cmax = Cs.max()
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(ts, Cs, color="#5b3a8c", lw=2)
ax.scatter([tmax], [cmax], color="#c2416b", zorder=3)
ax.annotate(f"Cmax = {cmax:.1f} mg/L\nTmax = {tmax:.1f} h", (tmax, cmax), xytext=(tmax + 3, cmax))
ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)"); ax.set_title("A single oral dose: absorb, peak, eliminate")
save_fig("oral"); plt.show()
R["cmax"] = f"{cmax:.1f}"; R["tmax"] = f"{tmax:.1f}"
```

![Figure 16-2. One oral dose. The curve climbs as the drug is absorbed from the gut, peaks at Tmax when absorption and elimination balance, then falls along the elimination slope. The peak height Cmax and its timing are what a "take with food" label is quietly tuning.](images/oral.png)

The peak is {{cmax}} mg/L at {{tmax}} h. Absorption blunts the sharp spike of an injection into a gentler hump, usually a good thing: it is the difference between a safe pill and a dangerous one with the same total dose.

## Repeated doses: accumulation and steady state

You rarely take one dose. Give the same dose every $\tau$ hours and the levels **accumulate**, because each dose lands before the previous one has fully cleared, until a balance is reached where the amount cleared each interval equals the dose: **steady state**. For an IV drug the steady-state peak is $C_{ss} = (D/V_d)/(1-e^{-k_e\tau})$, and it takes about $4$–$5$ half-lives to get there, regardless of dose.

```python
ts, Cs = simulate(500, 12, 10, ka, ke, Vd, t_end=140)
MEC, MTC = 4.0, 14.0                                # therapeutic window: min effective, max tolerated
fig, ax = plt.subplots(figsize=(9, 4.3))
ax.plot(ts, Cs, color="#5b3a8c", lw=1.8)
ax.axhspan(MEC, MTC, color="#1f8a4c", alpha=0.12, label="therapeutic window")
ax.axhline(MTC, color="#c23a4f", ls="--", lw=1); ax.axhline(MEC, color="#c2416b", ls="--", lw=1)
ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)")
ax.set_title("Dosing every 12 h: accumulation to steady state"); ax.legend(loc="upper right")
save_fig("multi"); plt.show()
ss_peak = Cs[ts > 100].max(); ss_trough = Cs[ts > 100][np.argmin(Cs[ts > 100])]
R["ss_peak"] = f"{ss_peak:.1f}"; R["ss_trough"] = f"{ss_trough:.1f}"
print(f"steady-state peak {ss_peak:.1f}, trough {ss_trough:.1f} mg/L; window {MEC}-{MTC}")
```

![Figure 16-3. The same 500 mg dose every 12 hours. Levels rise over the first few days (4–5 half-lives) to a steady state that oscillates between a peak and a trough, here comfortably inside the green therapeutic window. Early doses sit too low: the drug has not yet "loaded".](images/multi.png)

At steady state the level sawtooths between {{ss_peak}} (peak) and {{ss_trough}} mg/L (trough). Two design levers are visible: the **dose** sets how high the peaks go, and the **interval** $\tau$ sets how deep the troughs fall between them. A good regimen keeps the whole sawtooth inside the window.

## The loading dose: skip the wait

Those first slow days are a problem for an infection or a clot. A **loading dose**, one larger first dose, jumps straight to steady-state levels, after which normal maintenance doses hold it there. This is why antibiotics and many drugs start with "take two, then one".

```python
ts0, Cs0 = simulate(500, 12, 10, ka, ke, Vd, t_end=140)
tsL, CsL = simulate(500, 12, 10, ka, ke, Vd, t_end=140, loading=1200)   # big first dose
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(ts0, Cs0, color="#8aa0c8", lw=1.8, label="no loading dose")
ax.plot(tsL, CsL, color="#5b3a8c", lw=1.8, label="1200 mg loading, then 500 mg")
ax.axhspan(MEC, MTC, color="#1f8a4c", alpha=0.12)
ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)")
ax.set_title("A loading dose reaches the window immediately"); ax.legend(loc="lower right")
save_fig("loading"); plt.show()
```

![Figure 16-4. With a loading dose (purple) the drug reaches therapeutic levels from the first day instead of creeping up over several (grey). The maintenance dose is unchanged; only the first dose is bigger. This is how you get a drug working *now* without changing its steady state.](images/loading.png)

::playground animations/dose_lab.html 660

The playground is this simulator: slide the dose, interval, absorption and half-life, and watch the curve try to stay inside the therapeutic window. Try to find a once-daily schedule that works, then see what a shorter half-life does to it.

## Pharmacodynamics: concentration to effect

PK gets the drug to a concentration; **pharmacodynamics** (PD) turns concentration into *effect*. Effect almost never rises forever, it saturates when every target is occupied, giving the **Emax / Hill** curve (the same binding saturation as prerequisite P13):
$$E = \frac{E_{\max}\, C^{\,h}}{EC_{50}^{\,h} + C^{\,h}},$$
where $EC_{50}$ is the concentration for half-maximal effect and the **Hill coefficient** $h$ sets how switch-like the response is.

```python
C_axis = np.linspace(0, 40, 400)
EC50, Emax = 6.0, 100.0
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for h, col in [(1, "#8aa0c8"), (2, "#5b3a8c"), (4, "#c2416b")]:
    E = Emax * C_axis ** h / (EC50 ** h + C_axis ** h)
    ax.plot(C_axis, E, color=col, lw=2, label=f"Hill h = {h}")
ax.axvline(EC50, color="0.6", ls="--"); ax.text(EC50 + 0.4, 10, "EC50")
ax.set_xlabel("drug concentration (mg/L)"); ax.set_ylabel("effect (% of max)")
ax.set_title("Dose–response: effect saturates (Emax / Hill)"); ax.legend()
save_fig("hill"); plt.show()
```

![Figure 16-5. The concentration–effect curve for three Hill coefficients. All saturate at Emax; a higher Hill coefficient makes the response more switch-like (steeper around EC50). Past saturation, more drug buys no extra effect, only extra toxicity risk, which is exactly why "more is better" is wrong for drugs.](images/hill.png)

Overlaying PK on PD closes the loop: the therapeutic window's lower edge is roughly the concentration giving a useful effect (near $EC_{50}$), and its upper edge is where toxicity's own Hill curve starts to climb. The **therapeutic index**, the ratio of toxic to effective concentration, is how much room there is between them, wide for ibuprofen, frighteningly narrow for warfarin or digoxin, which is why those need blood-level monitoring.

:::trap
A bigger dose does **not** give a proportionally bigger effect once you are on the flat top of the Hill curve, it just pushes you toward the toxic curve. Students (and patients) assume more drug means more benefit; past saturation it means only more harm. The job of dosing is to sit on the useful part of the effect curve while staying below the toxic one, not to maximise concentration.
:::

## Designing a dose, end to end

This is the real deliverable. Given a target window $[C_{\min}, C_{\max}]$ and the drug's $k_a, k_e, V_d$, pick a maintenance dose and interval so the steady-state sawtooth fits inside. The interval is bounded by the half-life (too long and the trough falls below $C_{\min}$); the dose is then chosen to put the peak safely under $C_{\max}$. A loading dose fixes the slow start.

```python
def steady_state_band(dose, tau, ka, ke, Vd, F=1.0):
    ts, Cs = simulate(dose, tau, int(120 / tau) + 1, ka, ke, Vd, t_end=max(120, 10 * tau))
    late = Cs[ts > 0.7 * ts[-1]]
    return late.min(), late.max()

# search dose/interval combos for a fit inside [4, 14]
best = None
for tau in [8, 12, 24]:
    for dose in range(100, 1400, 50):
        lo, hi = steady_state_band(dose, tau, ka, ke, Vd)
        if lo >= MEC and hi <= MTC:
            width = hi - lo
            if best is None or tau > best[0]:        # prefer the most convenient (longest) interval
                best = (tau, dose, lo, hi)
print("a regimen that fits the window:")
print(f"  {best[1]} mg every {best[0]} h  ->  trough {best[2]:.1f}, peak {best[3]:.1f} mg/L")
R["reg_dose"] = best[1]; R["reg_tau"] = best[0]
```

The search finds **{{reg_dose}} mg every {{reg_tau}} hours** keeps the steady-state levels inside the window. That line, a dose and an interval, is what all the differential equations were for, and it is exactly the reasoning behind the number on a prescription label.

## Summary

| Idea | One line |
|---|---|
| One-compartment model | body as a leaky bucket; $dC/dt=-k_eC$, exponential decay |
| Half-life | $t_{1/2}=\ln2/k_e$; time to halve; sets dosing frequency |
| Clearance & $V_d$ | clearance is removal rate; $V_d$ is apparent spread; $t_{1/2}=\ln2\,V_d/CL$ |
| Oral absorption | gut feeds blood at rate $k_a$; gives a peak (Cmax at Tmax) |
| Steady state | repeated doses accumulate over ~4–5 half-lives |
| Loading dose | a big first dose reaches steady state immediately |
| Emax / Hill | effect saturates with concentration; more is not better |
| Therapeutic window | keep the sawtooth above effective, below toxic |

:::check
1. A drug's half-life is 6 h. Roughly how long until repeated dosing reaches steady state? *(About 4–5 half-lives, so ~24–30 h.)*
2. Two drugs have the same half-life but very different clearances. How? *(Different volumes of distribution; half-life is the ratio $\ln2\,V_d/CL$.)*
3. Why does oral dosing give a lower, later peak than the same dose IV? *(Absorption spreads the input over time instead of delivering it all at once.)*
4. What does a loading dose change, and what does it leave unchanged? *(It reaches steady-state levels immediately; it does not change the steady state itself, which the maintenance dose sets.)*
5. You are already on the flat top of the Hill curve. What does doubling the dose achieve? *(Almost no extra effect, but more toxicity risk.)*
:::

:::exercise
Shorten the half-life and rescue the regimen. (a) Re-run the designed regimen with $k_e$ doubled (half the half-life), keeping everything else. Show that the trough now falls below $C_{\min}$. (b) Fix it two ways: first by shortening the interval $\tau$, then by using a slow-release formulation (model this as a smaller $k_a$, spreading absorption out). (c) Which fix keeps the once-or-twice-daily convenience, and what is the cost of each? Relate your answer to why extended-release pills exist.
:::

<details><summary>Solution sketch</summary>

```python
ke2 = 2 * ke                                        # half the half-life
lo, hi = steady_state_band(best[1], best[0], ka, ke2, Vd)
print(f"same regimen, shorter half-life: trough {lo:.1f} (need >= {MEC})")   # now too low

# fix 1: shorter interval
for tau in [4, 6, 8]:
    lo, hi = steady_state_band(best[1], tau, ka, ke2, Vd)
    print(f"  every {tau} h -> trough {lo:.1f}, peak {hi:.1f}")

# fix 2: slow-release (smaller ka spreads the dose out, flattening peaks and troughs)
for ka_sr in [1.1, 0.4, 0.2]:
    lo, hi = steady_state_band(best[1] * 2, 12, ka_sr, ke2, Vd)
    print(f"  slow-release ka={ka_sr}, 2x dose every 12 h -> trough {lo:.1f}, peak {hi:.1f}")
```

Doubling $k_e$ halves the half-life, so the drug falls further between doses and the trough drops below the effective level. Shortening the interval restores the trough but means dosing more often, inconvenient and easy to forget. A slow-release formulation (smaller $k_a$) instead drip-feeds the drug, flattening the whole sawtooth: the peaks come down (safer) and the troughs come up (still effective), so a larger dose can be given *less* often while staying in the window. That flattening, trading a sharp peak for a long plateau, is the entire reason extended-release and depot formulations exist: they let a short-half-life drug be taken once or twice a day instead of every few hours.

</details>
