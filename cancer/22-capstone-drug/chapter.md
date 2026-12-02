---
title: "Capstone: a drug-discovery campaign"
label: Cancer research and capstones · Chapter 22
number: "22"
subtitle: One project that uses everything. We run a realistic early-stage drug-discovery campaign against a cancer target, end to end, build a QSAR model, screen a library, rank with it, filter for drug-likeness and oral absorption, and triage a few hundred molecules down to a shortlist worth making, then ask the evolutionary question of whether our shortlist can resist resistance.
notebook: capstone_drug.ipynb
time: About 4 hours
needs: Chapters 13–16 and 19
prev: ../21-survival/index.html
prev_title: 21 · Survival analysis
next: ../23-capstone-oncology/index.html
next_title: 23 · Capstone: precision oncology
---

This is a **capstone**: no new theory, just the whole pipeline working together on a real problem. Our goal is the one every medicinal-chemistry team faces, start from a validated target and a pile of candidate molecules, and end with a short, defensible list worth the expense of synthesis and testing. We will build a predictive model (chapter 14), screen and rank a library, filter for the properties a drug actually needs (chapters 13, 16), and finish by thinking like chapter 19 about whether our hits could survive resistance. Every step is modest; the value is in chaining them into a decision.

:::eli5
Finding a drug is like hiring for one impossibly demanding job from millions of applicants, but you can only interview a handful. So you build a series of cheap filters: first predict who is strong enough (potent against the target), then throw out anyone the body cannot absorb or that looks toxic or impossible to make, then take a closer look at the survivors. Each filter is imperfect, but stacked together they turn millions of molecules into a shortlist of a few dozen you can actually test. This chapter runs that funnel on real data and shows how the shortlist is built and defended.
:::

## The campaign in one picture

A real campaign is a **funnel**: cheap, fast, approximate filters first (they handle millions of molecules), expensive accurate ones last (only a few molecules survive to reach them). We run these stages on a library of real EGFR-targeting molecules (our lung-cancer target from chapters 11–15):

1. **Predict potency** with a QSAR model, rank the library (chapter 14).
2. **Keep the drug-like** molecules (Lipinski's rules, chapter 13).
3. **Flag poor absorption / ADMET** liabilities (chapter 16's world).
4. **Score overall quality** (QED) and assemble a consensus shortlist.
5. **Check chemical diversity** so the shortlist is robust to resistance (chapter 19).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
import warnings; warnings.filterwarnings("ignore")
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

data = pd.read_csv("datasets/egfr_bioactivity.csv")
data["mol"] = data["smiles"].apply(Chem.MolFromSmiles)
data = data[data["mol"].notna()].reset_index(drop=True)
data["pIC50"] = -np.log10(data["ic50_nM"] * 1e-9)
print(f"library of {len(data)} candidate molecules against EGFR")
R["n_lib"] = len(data)
```

## Stage 1 — a QSAR model to rank the library

We split the library honestly (a **scaffold split**, chapter 14, so training and screening sets share no core structures), train a random forest on Morgan fingerprints, and use it to predict potency for the "unknown" screening half. Ranking by that prediction is our cheap first filter.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

def fingerprint(mol):
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048))
X = np.array([fingerprint(m) for m in data["mol"]])
data["scaffold"] = data["mol"].apply(lambda m: MurckoScaffold.MurckoScaffoldSmiles(mol=m) or "")

# scaffold split: whole scaffolds go to train or screen, never both
rng = np.random.default_rng(0)
scaffolds = data["scaffold"].unique(); rng.shuffle(scaffolds)
train_scaf = set(scaffolds[: int(0.6 * len(scaffolds))])
is_train = data["scaffold"].isin(train_scaf).values
model = RandomForestRegressor(300, random_state=0, n_jobs=-1).fit(X[is_train], data["pIC50"].values[is_train])
data["pred_pIC50"] = model.predict(X)
screen = data[~is_train].copy().reset_index(drop=True)      # the molecules we "don't know"

active = (screen["pIC50"] > 6.5).astype(int)                # truth, used only to score our ranking
auc = roc_auc_score(active, screen["pred_pIC50"])
order = screen["pred_pIC50"].values.argsort()[::-1]
recov = np.cumsum(active.values[order]) / active.sum()
ef10 = recov[int(0.1 * len(screen))] / 0.1
print(f"screening set: {len(screen)} molecules, ranking AUC {auc:.2f}, top-10% enrichment {ef10:.1f}x")
R["auc"] = f"{auc:.2f}"; R["ef10"] = f"{ef10:.1f}"
```

The QSAR ranker reaches AUC {{auc}} and concentrates the actives, testing just the top 10% of the ranked library recovers an **enrichment** of about {{ef10}}× over random. That is the first big narrowing: instead of testing everything, we focus on the predicted-potent top slice.

## Stage 2 — drug-likeness and ADMET filters

Potency is necessary but nowhere near sufficient. A molecule must also get into the body, survive it, and be makeable. We compute the classic **Lipinski rule-of-five** properties (chapter 13) and the **QED** drug-likeness score, plus absorption-related descriptors (TPSA, rotatable bonds) that foreshadow the PK of chapter 16.

```python
def properties(m):
    return dict(MW=Descriptors.MolWt(m), logP=Crippen.MolLogP(m),
                HBD=Descriptors.NumHDonors(m), HBA=Descriptors.NumHAcceptors(m),
                TPSA=Descriptors.TPSA(m), RotB=Descriptors.NumRotatableBonds(m), QED=QED.qed(m))
props = pd.DataFrame([properties(m) for m in screen["mol"]])
screen = pd.concat([screen, props], axis=1)
screen["ro5_pass"] = ((screen.MW <= 500) & (screen.logP <= 5) & (screen.HBD <= 5) & (screen.HBA <= 10))
screen["absorb_ok"] = (screen.TPSA <= 140) & (screen.RotB <= 10)      # oral-absorption rules of thumb

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].hist(screen.MW, bins=30, color="#5b3a8c"); axes[0].axvline(500, color="#c2416b", ls="--"); axes[0].set_xlabel("molecular weight"); axes[0].set_title("Lipinski: MW ≤ 500")
axes[1].hist(screen.logP, bins=30, color="#5b3a8c"); axes[1].axvline(5, color="#c2416b", ls="--"); axes[1].set_xlabel("logP"); axes[1].set_title("Lipinski: logP ≤ 5")
axes[2].hist(screen.QED, bins=30, color="#5b3a8c"); axes[2].axvline(0.5, color="#c2416b", ls="--"); axes[2].set_xlabel("QED drug-likeness"); axes[2].set_title("overall quality")
save_fig("properties"); plt.show()
print(f"{screen.ro5_pass.mean():.0%} pass rule-of-five, {screen.absorb_ok.mean():.0%} pass absorption rules")
R["ro5"] = f"{screen.ro5_pass.mean():.0%}"
```

![Figure 22-1. Property distributions of the screened library with filter thresholds (dashed). Many molecules are drug-like, but a meaningful fraction fail on size, lipophilicity or overall quality, and those failures would doom a potent compound later, so we filter them now, cheaply, rather than discovering the problem after synthesis.](images/properties.png)

## Stage 3 — the triage funnel

Now we chain the filters. Each stage removes molecules; what survives all of them is the shortlist. The funnel plot is the single most important picture in a campaign review: it shows where the candidates went.

```python
stage_names = ["full library", "predicted potent\n(top 25%)", "+ drug-like\n(Ro5)", "+ good absorption", "+ QED > 0.5"]
thr = np.quantile(screen.pred_pIC50, 0.75)
s1 = screen
s2 = s1[s1.pred_pIC50 >= thr]
s3 = s2[s2.ro5_pass]
s4 = s3[s3.absorb_ok]
s5 = s4[s4.QED > 0.5]
counts = [len(s1), len(s2), len(s3), len(s4), len(s5)]
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh(range(len(counts))[::-1], counts, color=["#cdbdf0", "#9f7fd6", "#7a57b8", "#5b3a8c", "#3f2470"])
for i, c in enumerate(counts): ax.text(c + 2, len(counts) - 1 - i, f"{c}", va="center")
ax.set_yticks(range(len(counts))[::-1]); ax.set_yticklabels(stage_names); ax.set_xlabel("molecules remaining")
ax.set_title("The triage funnel: a library becomes a shortlist")
save_fig("funnel"); plt.show()
shortlist = s5.sort_values("pred_pIC50", ascending=False)
R["n_short"] = len(shortlist)
# how enriched for true actives is the shortlist?
R["short_active"] = f"{(shortlist['pIC50'] > 6.5).mean():.0%}"
print(f"shortlist: {len(shortlist)} molecules; {(shortlist['pIC50']>6.5).mean():.0%} are truly active")
```

![Figure 22-2. The triage funnel. Each stacked filter, predicted potency, then Lipinski drug-likeness, then absorption, then overall quality, shrinks the candidate set. The handful at the bottom are the molecules worth the lab's time; everything above was removed by a cheap computation rather than an expensive experiment.](images/funnel.png)

The funnel turns {{n_lib}}-odd candidates into a shortlist of {{n_short}}, of which {{short_active}} are genuinely active, a vast improvement over testing at random, achieved before making a single compound. That concentration of true actives is the entire economic argument for computational triage.

::playground animations/triage_lab.html 640

The playground is this funnel, live: drag the potency, drug-likeness and absorption thresholds and watch the shortlist grow or shrink, and watch the trade-off, strict filters give a cleaner but smaller (and less diverse) list.

## Stage 4 — defend the shortlist against resistance

A single potent chemotype is fragile: chapter 19 showed that a tumour evolves resistance to a single mechanism. A good shortlist therefore spans **several distinct scaffolds**, so that if one series fails (toxicity, or resistance in the clinic) others remain. We check the scaffold diversity of our shortlist.

```python
scaf_counts = shortlist["scaffold"].value_counts()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(range(len(scaf_counts)), scaf_counts.values, color="#5b3a8c")
ax.set_xlabel("distinct scaffold (chemical series)"); ax.set_ylabel("molecules in shortlist")
ax.set_title(f"Shortlist spans {len(scaf_counts)} chemical series")
save_fig("diversity"); plt.show()
R["n_scaffolds"] = len(scaf_counts)
print(f"shortlist covers {len(scaf_counts)} distinct scaffolds")
# export per-molecule data for the interactive triage funnel
import json
export = screen[["pred_pIC50", "pIC50", "MW", "logP", "QED", "TPSA", "RotB", "HBD", "HBA"]].round(2)
export["active"] = (screen["pIC50"] > 6.5).astype(int)
Path("animations").mkdir(exist_ok=True)
Path("animations/triage.js").write_text("const TRIAGE = " + json.dumps(export.to_dict("records")) + ";")
```

![Figure 22-3. The number of molecules per distinct scaffold in the shortlist. A shortlist spread across several series (not all variations of one core) is a hedge: it gives the project backup chemotypes if the lead series fails for toxicity or runs into resistance, exactly the diversification logic of combination therapy in chapter 19.](images/diversity.png)

Our shortlist spans {{n_scaffolds}} distinct scaffolds, so the campaign is not betting everything on one chemical idea. In a real project each surviving series would now go to **docking** against the target structure (chapter 15) for a structure-based sanity check and pose hypothesis, then to synthesis and a real potency assay, whose results feed back to retrain the QSAR model, the loop that drives a campaign forward.

## What a real campaign adds

Our capstone is faithful in shape but simplified in scale. A production campaign screens **millions** of virtual molecules (not hundreds), uses **docking and free-energy** calculations on the survivors (chapter 15), runs **experimental ADMET assays** (metabolic stability, permeability, hERG toxicity) that our descriptor rules only approximate, and iterates for years through **design–make–test–analyse** cycles. But the logic is exactly what we built: a model to prioritise, a funnel of filters to triage, diversity for robustness, and a constant loop back to experiment. Master the small version and the large one is the same thing with more compute and more chemists.

## Summary

| Stage | Tool | Chapter |
|---|---|---|
| Rank by predicted potency | QSAR random forest | 14 |
| Keep drug-like molecules | Lipinski rule-of-five, QED | 13 |
| Flag poor absorption | TPSA, rotatable bonds | 16 |
| Visualise the triage | the funnel | — |
| Ensure robustness | scaffold diversity | 19 |
| Next steps | docking, synthesis, assay, retrain | 15, loop |

:::check
1. Why is a drug-discovery pipeline arranged as a funnel with cheap filters first? *(Cheap, fast, approximate filters can handle millions of molecules; expensive accurate ones (docking, synthesis) are reserved for the few survivors.)*
2. Why rank the library with a QSAR model instead of testing molecules at random? *(The model enriches the top of the list for actives, so testing the top slice finds far more hits per experiment.)*
3. Why apply drug-likeness and absorption filters even to a very potent molecule? *(Potency is useless if the molecule cannot be absorbed, is toxic, or cannot be made; these liabilities would kill it later, so filter early.)*
4. Why does a good shortlist span several scaffolds rather than being the best single series? *(Diversity hedges against one series failing for toxicity or resistance, the chapter-19 logic.)*
5. What feeds back into the QSAR model to improve the next cycle? *(The experimental potency results of the molecules you made and tested.)*
:::

:::exercise
Tune the funnel for two different goals. (a) Using the interactive triage (or the code), find thresholds that produce a *small, high-confidence* shortlist (maximise the fraction of true actives, accept few molecules). (b) Then find thresholds for a *broad, diverse* shortlist (more molecules and more scaffolds, accepting a lower hit rate). (c) Tabulate shortlist size, true-active fraction, and number of scaffolds for each. (d) Argue which you would choose if this were the *first* campaign against a brand-new target with no backup series, and which if you already had two lead series and needed only to top up one of them. Relate your reasoning to risk and to resistance.
:::

<details><summary>Solution sketch</summary>

```python
def triage(pot_q, qed_min, strict_absorb):
    s = screen[screen.pred_pIC50 >= np.quantile(screen.pred_pIC50, pot_q)]
    s = s[s.ro5_pass & (s.QED >= qed_min)]
    if strict_absorb: s = s[s.absorb_ok & (s.TPSA <= 100)]
    return len(s), (s.pIC50 > 6.5).mean() if len(s) else 0, s.scaffold.nunique()

print("high-confidence:", triage(0.9, 0.6, True))   # strict
print("broad/diverse:  ", triage(0.6, 0.4, False))  # permissive
```

The strict thresholds yield a small shortlist with a high true-active fraction but few scaffolds: a confident but narrow bet. The permissive thresholds give more molecules across more series at a lower hit rate: a broader, riskier-per-molecule but better-diversified bet. For a *first* campaign against a new target with no backups, the broad/diverse list is usually wiser: you do not yet know which chemical series will survive later toxicity and resistance problems, so you buy optionality by keeping several series alive, accepting that more of the individual molecules will fail. If you already have two solid lead series and just need more analogues of one, the strict, high-confidence list is better: you are exploiting a known-good region of chemical space and want the few best molecules, not breadth. This is the explore-versus-exploit trade-off, and the resistance logic of chapter 19 tilts early-stage projects toward exploration: never let a program depend on a single chemotype that one mutation could defeat.

</details>
