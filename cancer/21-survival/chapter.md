---
title: Survival analysis
label: Cancer research and capstones · Chapter 21
number: "21"
subtitle: The central question of a cancer trial is simple, does the treatment help people live longer?, but the data are awkward, some patients are still alive when the study ends, so you never see their full survival time. We build the tools that handle this censoring from scratch, the Kaplan–Meier curve, the log-rank test, and Cox regression, the statistical backbone of clinical oncology.
notebook: survival.ipynb
time: About 3 hours
needs: Primers S2 and S3; chapters 8 and 20
prev: ../20-cancer-genomics/index.html
prev_title: 20 · Cancer genomics
next: ../22-capstone-drug/index.html
next_title: 22 · Capstone: drug discovery
---

Does a new drug extend life? Does a gene predict a worse prognosis? These are **time-to-event** questions, and they have a peculiar difficulty: when the study ends, many patients are still alive, so you know only that they survived *at least* this long, not how long they will ultimately live. Ignoring them or guessing their death dates both bias the answer. **Survival analysis** is the body of methods built to handle this **censoring** correctly, and it underlies essentially every clinical cancer study. We build its three pillars from first principles.

:::eli5
Suppose you want to know how long a treatment lets patients live, but your study only ran for five years, and plenty of patients are happily still alive at the end. You cannot just average the death times you observed, that throws away the survivors and makes the drug look worse than it is. Survival analysis is the clever bookkeeping that uses every patient for exactly as long as you watched them: a survivor "still alive at year 5" counts as real evidence of living at least five years. From that it draws the famous stair-step survival curve, tests whether two curves really differ, and measures how much a risk factor (a gene, a dose, an age) changes your odds.
:::

:::prereq
<ul>
<li><b>Primer S2 (significance)</b>: p-values and confidence intervals. The log-rank test produces a p-value, and the Cox model a confidence interval, you'll read both here.</li>
<li><b>Primer S3 (regression/GLM)</b>: the Cox model is a regression where the coefficient becomes a <b>hazard ratio</b>, the same shape as the odds ratios and fold-changes there.</li>
<li><b>Maths</b>: exponentials and logs, and the idea of a probability. No heavy calculus.</li>
<li><b>Chapters 8 and 20</b> for the genomics the risk-score example builds on.</li>
</ul>
:::

:::tools
<b>What the industry uses.</b> In Python the standard survival library is <b>lifelines</b> (<code>KaplanMeierFitter</code>, <code>CoxPHFitter</code>) with <b>scikit-survival</b> for machine-learning survival models; in R it's the <code>survival</code> package. <code>statsmodels</code> also has a Cox model (<code>PHReg</code>). We build Kaplan-Meier, the log-rank test and Cox by hand first, because they're short and you learn far more seeing the machinery, then we check our from-scratch numbers against <b>lifelines</b> so you can see they agree and know how to drive the real tool.
:::

## Censoring: the problem that defines the field

A patient is **censored** if the study ends, or they drop out, while they are still alive (or event-free). We know their survival exceeds their observed follow-up, but not by how much. We simulate a cohort: true survival times are random, but each is only observed up to the study's end or the patient's dropout.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats
from scipy.optimize import minimize
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

rng = np.random.default_rng(0)
def make_cohort(n, median_months, hazard_ratio=1.0, study_end=60, dropout=0.15):
    rate = np.log(2) / median_months * hazard_ratio          # exponential hazard
    true_time = rng.exponential(1 / rate, n)
    drop_time = np.where(rng.random(n) < dropout, rng.uniform(0, study_end, n), study_end)
    obs = np.minimum(true_time, drop_time)
    event = (true_time <= drop_time).astype(int)             # 1 = death observed, 0 = censored
    return np.round(obs, 1), event

time, event = make_cohort(60, 24)
# show the first 18 patients as follow-up lines
fig, ax = plt.subplots(figsize=(8, 4.2))
for i in range(18):
    ax.plot([0, time[i]], [i, i], color="0.6", lw=1)
    ax.scatter(time[i], i, color=("#c23a4f" if event[i] else "#1f8a4c"),
               marker=("X" if event[i] else "o"), s=45, zorder=3)
ax.set_xlabel("months of follow-up"); ax.set_yticks([]); ax.set_ylabel("patients")
ax.scatter([], [], color="#c23a4f", marker="X", label="death (event)")
ax.scatter([], [], color="#1f8a4c", marker="o", label="censored (still alive / left)")
ax.legend(loc="lower right"); ax.set_title("Each patient is watched for a different length of time")
save_fig("censoring"); plt.show()
print(f"{event.sum()} deaths observed, {(1-event).sum()} patients censored out of {len(event)}")
R["n_cens"] = int((1 - event).sum())
```

![Figure 21-1. Follow-up for 18 patients. Each line is how long we watched that patient; a red X is an observed death, a green circle a censoring (alive at study end or dropped out). The green patients carry real information, they survived at least that long, and the whole challenge is using them correctly rather than discarding them.](images/censoring.png)

Of 60 patients, {{n_cens}} are censored. Throwing them away would waste most of the data and bias the result; the methods below use every patient for exactly the time they were observed.

## The Kaplan–Meier estimator, from scratch

The **Kaplan–Meier** curve estimates the survival function $S(t)$, the probability of surviving past time $t$, without assuming any shape. The idea: at each moment a death occurs, multiply survival by the fraction of the still-at-risk group who survived it. Censored patients simply leave the at-risk group when their follow-up ends, contributing until then.
$$S(t) = \prod_{t_i \le t}\left(1 - \frac{d_i}{n_i}\right),$$
where at each death time $t_i$, $d_i$ is the number of deaths and $n_i$ the number still at risk.

```python
def kaplan_meier(time, event):
    ts = np.sort(np.unique(time[event == 1]))                # times where a death happened
    surv, S, curve_t, curve_S = 1.0, [], [0.0], [1.0]
    for ti in ts:
        n_risk = np.sum(time >= ti)                          # still at risk just before ti
        d = np.sum((time == ti) & (event == 1))              # deaths at ti
        surv *= (1 - d / n_risk)
        curve_t.append(ti); curve_S.append(surv)
    return np.array(curve_t), np.array(curve_S)

def median_survival(t, S):
    below = np.where(S <= 0.5)[0]
    return t[below[0]] if len(below) else np.inf

ct, cS = kaplan_meier(time, event)
med = median_survival(ct, cS)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.step(ct, cS, where="post", color="#5b3a8c", lw=2)
# mark censored patients as ticks on the curve
for c in time[event == 0]:
    Sc = cS[np.searchsorted(ct, c, side="right") - 1]
    ax.plot(c, Sc, "+", color="#1f8a4c", ms=8)
ax.axhline(0.5, color="0.7", ls="--"); ax.axvline(med, color="#c2416b", ls="--")
ax.annotate(f"median survival ≈ {med:.0f} mo", (med, 0.5), xytext=(med + 2, 0.55))
ax.set_ylim(0, 1); ax.set_xlabel("months"); ax.set_ylabel("survival probability S(t)")
ax.set_title("Kaplan–Meier survival curve (+ = censored)")
save_fig("km"); plt.show()
R["median"] = f"{med:.0f}"
```

![Figure 21-2. A Kaplan–Meier curve. It steps down only at observed deaths; green ticks mark censored patients leaving the risk set. The median survival is where the curve crosses 0.5. This staircase, reported in every oncology paper, is built from nothing but the sorted follow-up times and death flags.](images/km.png)

The estimated median survival is {{median}} months. Note the curve steps *only* at deaths and flattens through censorings, which is exactly how a survivor's partial information is honoured.

## Comparing two arms: the log-rank test

A trial compares a **treatment** arm to a **control** arm: do their survival curves differ more than chance allows? The **log-rank test** answers this. At each death time it compares the deaths actually seen in one group to the number **expected** if both groups shared the same risk, then accumulates the discrepancy into a chi-square statistic.

```python
time_c, event_c = make_cohort(140, 20)                         # control: median 20 mo
time_t, event_t = make_cohort(140, 20, hazard_ratio=0.6)       # treatment: 40% lower hazard
def logrank(t1, e1, t2, e2):
    times = np.sort(np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]])))
    O1, E1, V = 0.0, 0.0, 0.0
    for ti in times:
        n1 = np.sum(t1 >= ti); n2 = np.sum(t2 >= ti); n = n1 + n2
        d1 = np.sum((t1 == ti) & (e1 == 1)); d2 = np.sum((t2 == ti) & (e2 == 1)); d = d1 + d2
        if n < 2:
            continue
        O1 += d1; E1 += d * n1 / n                              # expected deaths in group 1
        V += d * (n1 / n) * (n2 / n) * (n - d) / (n - 1)        # hypergeometric variance
    chi2 = (O1 - E1) ** 2 / V
    return chi2, stats.chi2.sf(chi2, df=1)

chi2, p = logrank(time_c, event_c, time_t, event_t)
ctl = kaplan_meier(time_c, event_c); trt = kaplan_meier(time_t, event_t)
fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.step(*ctl, where="post", color="#c23a4f", lw=2, label="control")
ax.step(*trt, where="post", color="#1f8a4c", lw=2, label="treatment")
ax.set_ylim(0, 1); ax.set_xlabel("months"); ax.set_ylabel("survival probability")
ax.legend(); ax.set_title(f"Two arms compared  (log-rank p = {p:.4f})")
save_fig("logrank"); plt.show()
R["logrank_p"] = f"{p:.4f}"
print(f"log-rank chi2 = {chi2:.2f}, p = {p:.4f}")
```

![Figure 21-3. Survival curves for a control and a treatment arm. The treatment curve sits above the control, patients live longer. The log-rank test asks whether that separation is more than random; here the small p-value says yes. This is the primary analysis of most randomised survival trials.](images/logrank.png)

The log-rank p-value is {{logrank_p}}: the separation is unlikely to be chance, the treatment works. The log-rank test is the standard primary endpoint analysis precisely because it handles censoring and makes no assumption about the curves' shapes.

::playground animations/survival_lab.html 640

The playground is a trial simulator: set the treatment's effect size, the sample size and the censoring, and watch the two Kaplan–Meier curves and the log-rank p-value. It makes vivid why big effects, big trials and long follow-up all help you reach significance, and why a real effect can still be "not significant" in a small study.

## How much does a factor matter? Cox regression

The log-rank test says *whether* groups differ; **Cox proportional-hazards regression** says *by how much*, and handles continuous risk factors (age, a gene-expression score) too. It models each patient's hazard as a shared baseline multiplied by $e^{\beta x}$, so a one-unit increase in $x$ multiplies the hazard by the **hazard ratio** $e^{\beta}$. Cox's insight is that $\beta$ can be estimated without ever specifying the baseline, by maximising the **partial likelihood**: at each death, the risk of it falling on the patient who actually died, relative to all those still at risk.

```python
# build a dataset with one covariate x (0 = control, 1 = treatment) and known true HR 0.6
x = np.concatenate([np.zeros(len(time_c)), np.ones(len(time_t))])
T = np.concatenate([time_c, time_t]); E = np.concatenate([event_c, event_t])

def neg_log_partial_likelihood(beta, x, T, E):
    beta = beta[0]; ll = 0.0
    for i in np.where(E == 1)[0]:
        risk = T >= T[i]                                      # risk set at this death
        ll += beta * x[i] - np.log(np.sum(np.exp(beta * x[risk])))
    return -ll

res = minimize(neg_log_partial_likelihood, [0.0], args=(x, T, E), method="BFGS")
beta_hat = res.x[0]; HR = np.exp(beta_hat)
# standard error from the inverse Hessian
se = np.sqrt(res.hess_inv[0, 0]); ci = np.exp([beta_hat - 1.96 * se, beta_hat + 1.96 * se])
print(f"Cox hazard ratio for treatment = {HR:.2f}  (95% CI {ci[0]:.2f}–{ci[1]:.2f})")
print("true hazard ratio was 0.60")
R["HR"] = f"{HR:.2f}"; R["ci_lo"] = f"{ci[0]:.2f}"; R["ci_hi"] = f"{ci[1]:.2f}"
```

Cox recovers a hazard ratio of {{HR}} (95% CI {{ci_lo}}–{{ci_hi}}) for the treatment, close to the true 0.60 we simulated, and the confidence interval excludes 1, agreeing with the log-rank test that the effect is real. A hazard ratio of {{HR}} means the treatment reduces the instantaneous risk of death by roughly a third at any moment.

Now the check that matters for a real job: do our hand-built numbers match the standard tool? We hand the same data to **lifelines**, the library you'd actually use, and compare.

```python
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

# lifelines wants a tidy dataframe: one row per patient, with duration, event, and covariates
cox_df = pd.DataFrame({"time": T, "event": E, "treatment": x})
cph = CoxPHFitter().fit(cox_df, duration_col="time", event_col="event")
HR_lifelines = np.exp(cph.params_["treatment"])
print(f"our from-scratch Cox HR: {HR:.3f}")
print(f"lifelines Cox HR:        {HR_lifelines:.3f}   (should match)")

# lifelines also gives Kaplan-Meier in two lines, this is how you'd really draw a survival curve
kmf = KaplanMeierFitter()
kmf.fit(time, event)
print(f"median survival (lifelines): {kmf.median_survival_time_:.0f} months")
```

The from-scratch and lifelines hazard ratios agree to the decimal. That's the point of building it by hand once: now the one-liner isn't magic, you know exactly what `CoxPHFitter` is maximising and what its output means. On the job you'd use lifelines (or scikit-survival for ML-style survival models), but you'd read its results with the understanding you just built.

## Survival meets genomics: risk stratification

The real power is continuous covariates. Give Cox a patient's tumour **gene-expression risk score** (from the kind of model in chapter 8) and it quantifies how much that score changes prognosis. Splitting patients at the median score and drawing the two Kaplan–Meier curves is the standard way a new **prognostic biomarker** is presented, the separation of those curves is the biomarker's clinical value.

```python
score = rng.normal(0, 1, 160)                                  # a continuous molecular risk score
true_beta = 0.9
T2, E2 = make_cohort(160, 30)
# make survival depend on score: patients with higher score die sooner (rescale times)
T2 = np.round(T2 * np.exp(-true_beta * score / 2), 1)
high = score > np.median(score)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.step(*kaplan_meier(T2[high], E2[high]), where="post", color="#c23a4f", lw=2, label="high-risk score")
ax.step(*kaplan_meier(T2[~high], E2[~high]), where="post", color="#1f8a4c", lw=2, label="low-risk score")
_, p_strat = logrank(T2[high], E2[high], T2[~high], E2[~high])
ax.set_ylim(0, 1); ax.set_xlabel("months"); ax.set_ylabel("survival probability"); ax.legend()
ax.set_title(f"A molecular risk score stratifies prognosis (log-rank p = {p_strat:.1e})")
save_fig("stratify"); plt.show()
```

![Figure 21-4. Patients split into high- and low-risk by a molecular score; their survival curves separate sharply. This is exactly how multigene prognostic tests (like Oncotype DX for breast cancer) are validated and presented, and how a chapter-8 machine-learning model becomes a clinically actionable risk stratifier.](images/stratify.png)

## Traps that bite everyone

:::trap
Three classic mistakes. (1) **Ignoring censoring**, averaging only the observed death times, biases survival downward (you drop exactly the longest survivors). (2) **Immortal time bias**: defining a group by something that can only happen to patients who lived long enough (e.g. "patients who responded") makes that group look better for free, because they had to survive to qualify. (3) Reporting a hazard ratio **without its confidence interval**: an HR of 0.6 from 20 patients and from 2000 patients mean very different things. Cox's CI, the log-rank p-value, and an honest accounting of who was at risk when are what separate a real result from a mirage.
:::

## Summary

| Idea | One line |
|---|---|
| Censoring | survivors give partial info: "alive at least this long" |
| Kaplan–Meier | non-parametric survival curve; steps down at each death |
| Median survival | where the KM curve crosses 0.5 |
| Log-rank test | compares two curves via observed vs expected deaths |
| Cox regression | hazard = baseline × e^(βx); hazard ratio e^β |
| Partial likelihood | estimates β without the baseline hazard |
| Risk stratification | a continuous score splits patients into prognosis groups |

:::check
1. Why can't you just average the observed survival times to estimate mean survival? *(Censored survivors are dropped, biasing the estimate downward; you must use their partial information.)*
2. When does a Kaplan–Meier curve step down, and when does it stay flat? *(Down at observed deaths; flat through censorings.)*
3. What does the log-rank test compare at each death time? *(Observed deaths in a group versus the number expected if both groups shared the same risk.)*
4. A Cox model gives a hazard ratio of 0.5 for a drug. What does that mean? *(The drug roughly halves the instantaneous risk of the event at any time.)*
5. What is immortal time bias? *(Defining a group by an event that requires surviving long enough to experience it, which spuriously makes that group look better.)*
:::

:::exercise
How big a trial do you need? Statistical power in survival analysis depends on the number of *events* (deaths), not just patients. (a) Fix a true hazard ratio of 0.7 and, for sample sizes n = 40, 100, 300, 800 per arm, simulate many trials and record the fraction where the log-rank p < 0.05 (the power). (b) Plot power versus n. (c) Now fix n and vary the hazard ratio (0.9, 0.7, 0.5); how does power change? (d) Explain why a modest treatment effect can be real yet routinely "not significant" in a small trial, and why trials of good drugs for slow diseases (where few events occur) must be so large.
:::

<details><summary>Solution sketch</summary>

```python
def power(n_per_arm, hr, trials=120):
    hits = 0
    for _ in range(trials):
        tc, ec = make_cohort(n_per_arm, 24)
        tt, et = make_cohort(n_per_arm, 24, hazard_ratio=hr)
        if logrank(tc, ec, tt, et)[1] < 0.05:
            hits += 1
    return hits / trials

for n in [40, 100, 300, 800]:
    print(f"n={n}/arm, HR=0.7: power ≈ {power(n, 0.7):.2f}")
for hr in [0.9, 0.7, 0.5]:
    print(f"n=150/arm, HR={hr}: power ≈ {power(150, hr):.2f}")
```

Power climbs with sample size: a hazard ratio of 0.7 might be caught only ~30% of the time with 40 patients per arm but almost always with 800. It also climbs steeply as the effect strengthens, HR 0.5 is easy to detect, HR 0.9 is very hard. The reason is that significance is driven by the number of *events*: each death is a data point in the log-rank sum, so a trial with few deaths (small cohort, short follow-up, or a slowly fatal disease) simply has little information, no matter how many patients are enrolled. This is why a genuinely helpful drug can repeatedly fail to reach significance in underpowered studies (and why meta-analyses that pool many small trials can reveal effects none of them could individually), and why survival trials for early-stage or slow cancers must enrol thousands of patients and follow them for years, long enough to accumulate the events that carry the statistical signal.

</details>
