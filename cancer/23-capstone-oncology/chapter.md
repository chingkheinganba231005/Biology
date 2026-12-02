---
title: "Capstone: a precision-oncology analysis"
label: Cancer research and capstones · Chapter 23
number: "23"
subtitle: The final project. We take a cohort of cancer patients with gene-expression, mutation and survival data, and run the full precision-oncology analysis, discover molecular subtypes with unsupervised learning, test whether they predict survival, build a prognostic risk model, read each subtype's mutational signature for an actionable vulnerability, and turn it all into a treatment recommendation. Everything in the course, in one pipeline.
notebook: capstone_oncology.ipynb
time: About 4 hours
needs: Chapters 7, 8, 20 and 21
prev: ../22-capstone-drug/index.html
prev_title: 22 · Capstone: drug discovery
next: ../../index.html
next_title: Back to the course home
---

This closes the course. Precision oncology means treating a cancer by *what it is molecularly*, not just where it grew, and doing that requires every skill we have built: unsupervised learning to find subtypes (chapters 7–8), mutational signatures to read causes and vulnerabilities (chapter 20), survival analysis to prove a finding matters (chapter 21), and the evolutionary view to anticipate failure (chapter 19). We run the whole analysis on a cohort, from raw molecular tables to a recommendation a tumour board could act on.

:::eli5
Two patients with "the same" cancer can have completely different diseases underneath, driven by different broken genes, and respond to completely different drugs. Precision oncology reads each tumour's molecular profile to sort patients into meaningful groups, works out which group a new patient belongs to, predicts how aggressive their cancer is, and spots any specific weakness a drug could exploit. This chapter does that whole analysis on a group of patients: it finds the hidden subtypes in their data, shows the subtypes really do live and die differently, and ends by recommending a different treatment for each, exactly what a modern cancer centre tries to do.
:::

## The cohort: molecules plus outcomes

We assemble a cohort with what a real study has: a **gene-expression matrix** (patients × genes), each patient's **mutation burden** and dominant **mutational signature** (chapter 20), and **survival outcomes** (chapter 21). We simulate it with three hidden subtypes so the whole pipeline is reproducible and we can check our answers, but nothing downstream knows the truth.

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import minimize
from pathlib import Path
import json
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

rng = np.random.default_rng(0)
n, n_genes = 300, 60
sizes = [120, 100, 80]
subtype = np.concatenate([[k] * s for k, s in enumerate(sizes)])     # hidden truth
X = rng.normal(0, 1, (n, n_genes))
for k in range(3):                                                   # each subtype up-regulates its own gene block
    X[subtype == k, k * 15:(k + 1) * 15] += rng.normal(1.9, 0.3)
# survival: subtype 2 is aggressive; a 10-gene risk programme adds a continuous hazard
hr_sub = np.array([0.6, 1.0, 2.2])[subtype]
risk_program = X[:, 45:55].sum(1) / np.sqrt(10)                      # prognostic genes, unused by subtypes
rate = np.log(2) / 30.0 * hr_sub * np.exp(0.7 * risk_program)
true_t = rng.exponential(1 / rate); study_end = 60
event = (true_t <= study_end).astype(int); time = np.minimum(true_t, study_end).round(1)
# mutation burden: subtype 1 is hypermutated (a repair-deficiency signature)
TMB = rng.poisson(np.array([4, 22, 6])[subtype]).astype(float)
print(f"cohort: {n} patients, {n_genes} genes, {event.sum()} deaths observed")
print(f"(hidden) subtype sizes: {sizes}")
```

## Step 1 — discover subtypes without labels

A clinician does not get told the subtypes; they must be **discovered** from the molecular data. We standardise the expression, reduce it with **PCA** (chapter 7) and cluster with **k-means** (chapter 8), then check, using the hidden truth we kept aside, how well we recovered the real groups with the **adjusted Rand index** (1 = perfect).

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

Xs = StandardScaler().fit_transform(X)
pcs = PCA(n_components=2, random_state=0).fit_transform(Xs)
clusters = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xs)
ari = adjusted_rand_score(subtype, clusters)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
for k in range(3):
    a1.scatter(*pcs[subtype == k].T, s=18, label=f"true subtype {k}")
a1.set_title("Truth (hidden)"); a1.set_xlabel("PC1"); a1.set_ylabel("PC2"); a1.legend(fontsize=8)
for k in range(3):
    a2.scatter(*pcs[clusters == k].T, s=18)
a2.set_title(f"Discovered by clustering (ARI = {ari:.2f})"); a2.set_xlabel("PC1"); a2.set_ylabel("PC2")
save_fig("subtypes"); plt.show()
R["ari"] = f"{ari:.2f}"
```

![Figure 23-1. Left: patients in PCA space coloured by the true (hidden) subtype. Right: the same patients coloured by clusters our algorithm found knowing only the expression matrix. The clusters recover the real subtypes almost perfectly, molecular subtyping works, which is why unsupervised learning is the first step of nearly every genomics study.](images/subtypes.png)

Clustering recovers the hidden subtypes with an adjusted Rand index of {{ari}}, from the expression data alone. We now have a molecular label for every patient, without ever being told the answer.

## Step 2 — do the subtypes matter? Survival says yes

A subtype is only clinically meaningful if patients in different subtypes have different **outcomes**. We draw a Kaplan–Meier curve (chapter 21) for each discovered cluster and test them with the log-rank test.

```python
def kaplan_meier(t, e):
    ts = np.sort(np.unique(t[e == 1])); surv = 1.0; xs, ys = [0.0], [1.0]
    for ti in ts:
        surv *= 1 - np.sum((t == ti) & (e == 1)) / np.sum(t >= ti); xs.append(ti); ys.append(surv)
    return np.array(xs), np.array(ys)

def logrank_multi(t, e, groups):
    from scipy.stats import chi2 as chi2d
    labs = np.unique(groups); times = np.sort(np.unique(t[e == 1]))
    O = np.zeros(len(labs)); E = np.zeros(len(labs))
    for ti in times:
        risk = t >= ti; d = np.sum((t == ti) & (e == 1)); n_risk = risk.sum()
        for j, g in enumerate(labs):
            O[j] += np.sum((t == ti) & (e == 1) & (groups == g))
            E[j] += d * np.sum(risk & (groups == g)) / n_risk
    stat = np.sum((O - E) ** 2 / E)
    return stat, chi2d.sf(stat, df=len(labs) - 1)

fig, ax = plt.subplots(figsize=(7.5, 4.3))
for k in range(3):
    m = clusters == k
    ax.step(*kaplan_meier(time[m], event[m]), where="post", lw=2, label=f"subtype {k} (n={m.sum()})")
stat, p_sub = logrank_multi(time, event, clusters)
ax.set_ylim(0, 1); ax.set_xlabel("months"); ax.set_ylabel("survival probability")
ax.legend(); ax.set_title(f"Subtypes have different prognosis (log-rank p = {p_sub:.1e})")
save_fig("subtype_survival"); plt.show()
R["p_sub"] = f"{p_sub:.1e}"
```

![Figure 23-2. Kaplan–Meier survival by discovered subtype. The curves separate clearly, one subtype does markedly worse, so the molecular grouping is prognostic, not just a statistical artefact. A subtype that predicts survival is the minimum bar for it to be clinically useful.](images/subtype_survival.png)

The subtypes differ in survival with log-rank p = {{p_sub}}: the molecular grouping carries real prognostic information. A subtyping that did *not* separate survival would be a curiosity, not a clinical tool.

## Step 3 — a prognostic risk score, honestly validated

Beyond coarse subtypes, we want a continuous **risk score** for an individual patient. We fit a **Cox model** (chapter 21) on a held-out-validated gene score, then split patients at the median score into high- and low-risk and confirm the split predicts survival, on patients the model never saw.

```python
def cox_hr(x, T, E):
    def negll(b):
        b = b[0]; ll = 0.0
        for i in np.where(E == 1)[0]:
            risk = T >= T[i]; ll += b * x[i] - np.log(np.sum(np.exp(b * x[risk])))
        return -ll
    res = minimize(negll, [0.0], method="BFGS")
    return res.x[0], np.exp(res.x[0])

# a simple molecular risk score: projection on the risk-associated expression direction
tr = rng.random(n) < 0.6                                   # train / test split
score_dir = X[tr][event[tr] == 1].mean(0) - X[tr][event[tr] == 0].mean(0)   # genes up in those who died
score = StandardScaler().fit_transform((X @ score_dir).reshape(-1, 1)).ravel()
beta, HR = cox_hr(score[tr], time[tr], event[tr])
# validate on the test set: split by the train-derived median
cut = np.median(score[tr]); hi = (score > cut) & ~tr; lo = (score <= cut) & ~tr
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.step(*kaplan_meier(time[hi], event[hi]), where="post", color="#c23a4f", lw=2, label=f"high risk (n={hi.sum()})")
ax.step(*kaplan_meier(time[lo], event[lo]), where="post", color="#1f8a4c", lw=2, label=f"low risk (n={lo.sum()})")
stat, p_risk = logrank_multi(time[~tr], event[~tr], hi[~tr].astype(int))
ax.set_ylim(0, 1); ax.set_xlabel("months"); ax.set_ylabel("survival probability"); ax.legend()
ax.set_title(f"Risk score on held-out patients (HR/SD = {HR:.2f}, log-rank p = {p_risk:.1e})")
save_fig("risk_score"); plt.show()
R["HR"] = f"{HR:.2f}"; R["p_risk"] = f"{p_risk:.1e}"
```

![Figure 23-3. The gene-expression risk score, validated on held-out patients: splitting at the training-set median cleanly separates high- and low-risk survival. Because the split is applied to patients the model never saw, this separation is honest evidence (chapter 8) that the score generalises, not memorised noise.](images/risk_score.png)

Each standard deviation of the risk score multiplies the hazard by {{HR}}, and on **held-out** patients the high- and low-risk curves separate at log-rank p = {{p_risk}}. Validating on unseen patients is what makes this a prognostic *tool* rather than an overfit story, the honesty lesson of chapter 8, now with lives attached.

## Step 4 — read each subtype's vulnerability

Prognosis tells you *how bad*; a **vulnerability** tells you *what to do*. We profile the mutational burden by subtype: one subtype is **hypermutated**, carrying a repair-deficiency signature (chapter 20), which flags it for **immunotherapy** (many mutations make the tumour visible to the immune system).

```python
fig, ax = plt.subplots(figsize=(7, 3.8))
means = [TMB[clusters == k].mean() for k in range(3)]
ax.bar(range(3), means, color=["#5b3a8c", "#c2416b", "#1f8a4c"])
hyper = int(np.argmax(means))
ax.axhline(10, color="0.5", ls="--"); ax.text(2.5, 10.5, "high-TMB threshold", ha="right", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([f"subtype {k}" for k in range(3)])
ax.set_ylabel("mutations per tumour (TMB)"); ax.set_title(f"Subtype {hyper} is hypermutated → immunotherapy candidate")
save_fig("tmb"); plt.show()
R["hyper_subtype"] = hyper; R["hyper_tmb"] = f"{means[hyper]:.0f}"
# export per-patient data for the interactive cohort explorer
export = [dict(pc1=round(float(pcs[i,0]),2), pc2=round(float(pcs[i,1]),2), sub=int(clusters[i]),
               time=float(time[i]), event=int(event[i]), risk=round(float(score[i]),2), tmb=float(TMB[i]))
          for i in range(n)]
Path("animations").mkdir(exist_ok=True)
Path("animations/cohort.js").write_text("const COHORT = " + json.dumps(export) + ";")
```

![Figure 23-4. Mutation burden by subtype. One subtype carries far more mutations than the others, the fingerprint of a DNA-repair defect (chapter 20). Such tumours expose many abnormal proteins to the immune system, making them unusually responsive to immune-checkpoint inhibitors: a specific, actionable recommendation drawn straight from the molecular data.](images/tmb.png)

Subtype {{hyper_subtype}} averages {{hyper_tmb}} mutations per tumour, far above the rest, the kind of hypermutation that predicts response to immunotherapy. That is a concrete, molecularly justified treatment nomination, the goal of the entire pipeline.

::playground animations/cohort_lab.html 660

The playground is the cohort explorer: see the patients in molecular space coloured by subtype, with each subtype's survival curve, and a risk-score slider that re-stratifies the cohort and redraws the Kaplan–Meier curves live.

## Step 5 — the recommendation, and the caveat

Putting it together, each subtype gets a molecularly reasoned plan:

| Subtype | Molecular feature | Prognosis | Suggested approach |
|---|---|---|---|
| Good-risk | its expression programme | best survival | standard therapy; de-escalate if possible |
| Hypermutated | high TMB / repair defect | intermediate | **immunotherapy** (checkpoint inhibitor) |
| Aggressive | high-risk expression score | worst survival | intensive combination therapy; clinical trial |

:::idea
And then chapter 19 returns to temper every recommendation: whatever we give, the tumour will try to **evolve around it**. The hypermutated subtype that responds to immunotherapy is, by its very nature, a fast mutator, so it can also evolve immune escape; the aggressive subtype will select for resistance under any single drug. Precision oncology is therefore not a one-shot match of drug to tumour but an ongoing contest, which is why the field is moving toward monitoring tumours over time (liquid biopsies tracking clonal dynamics), adaptive scheduling, and combinations chosen to leave evolution no single escape. The molecular snapshot tells you where to start; the evolutionary view tells you to keep watching.
:::

## The whole course, in one pipeline

This capstone touched every part of the journey: the **molecular biology** that makes expression and mutations meaningful (Part 0), the **data handling** of a genomics matrix (Part 1), the **dimensionality reduction and machine learning** that found subtypes and risk scores (Part 2), the **mutational signatures** that read causes and vulnerabilities (chapter 20), the **survival analysis** that proved it clinically (chapter 21), and the **evolutionary dynamics** that keep us humble (chapter 19). That is computational biology: not any single technique, but the ability to move from a molecular measurement to a defensible, quantitative, clinically meaningful decision, and to know exactly how much to trust it.

## Summary

| Step | Tool | Chapter |
|---|---|---|
| Discover subtypes | PCA + k-means (unsupervised) | 7, 8 |
| Prove they matter | Kaplan–Meier + log-rank by subtype | 21 |
| Individual risk score | Cox model, held-out validation | 8, 21 |
| Find a vulnerability | mutational signature / TMB | 20 |
| Recommend treatment | integrate the above | — |
| Stay humble | tumour evolution and resistance | 19 |

:::check
1. Why must subtypes be *discovered* by unsupervised learning rather than read off a label? *(Real tumours do not come labelled; the molecular groups must be found from the data itself.)*
2. What makes a discovered subtype clinically meaningful rather than a statistical curiosity? *(It must predict a real outcome, e.g. separate survival curves.)*
3. Why validate the risk score on held-out patients? *(To show it generalises rather than memorising noise, the honesty requirement from chapter 8.)*
4. Why does a high mutation burden suggest immunotherapy? *(Many mutations produce many abnormal proteins the immune system can recognise, so checkpoint inhibitors work better.)*
5. Why is a molecular snapshot not the end of the story? *(The tumour evolves; resistance and immune escape mean treatment is an ongoing contest, chapter 19.)*
:::

:::exercise
Add a second data type and test whether it helps. Real precision oncology integrates *multiple* molecular layers. (a) Add a second simulated layer to the cohort, say a methylation matrix with its own subtype-related signal plus noise, and cluster on expression alone, methylation alone, and the two concatenated. (b) Compare the adjusted Rand index of each against the true subtypes. (c) Does integrating two noisy layers recover the subtypes better than either alone? (d) Then build a risk score from the combined data and test, on held-out patients, whether it stratifies survival better than the expression-only score. Discuss when adding data helps and when it just adds noise, connecting to the overfitting and feature-selection lessons of chapter 8.
:::

<details><summary>Solution sketch</summary>

```python
# a second layer with independent noise but the same underlying subtypes
M = rng.normal(0, 1, (n, n_genes))
for k in range(3):
    M[subtype == k, k * 15:(k + 1) * 15] += rng.normal(1.2, 0.3)      # weaker signal than expression
def ari_from(data):
    Z = StandardScaler().fit_transform(data)
    return adjusted_rand_score(subtype, KMeans(3, n_init=10, random_state=0).fit_predict(Z))
print("expression only:", round(ari_from(X), 2))
print("methylation only:", round(ari_from(M), 2))
print("both combined:   ", round(ari_from(np.hstack([X, M])), 2))
```

Each layer alone recovers the subtypes imperfectly because each is noisy; concatenating them usually recovers the subtypes *better*, because the two layers share the real subtype signal but have independent noise, so combining them averages the noise down while reinforcing the signal, the same reason ensembles and multi-gene scores beat single markers in chapter 8. But integration is not free: if the second layer carried little real signal and mostly noise, concatenating it would *dilute* the good features and could hurt clustering and overfit the risk model, which is why real multi-omics pipelines weight or select features across layers rather than naively stacking them. The rule is the chapter-8 rule: more data helps only when it adds signal faster than noise, and honest held-out validation is the only way to know which case you are in.

</details>
