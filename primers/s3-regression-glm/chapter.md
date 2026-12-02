---
title: "Regression and the GLM: the engine under DESeq2, logistic models and Cox"
label: Primers · Maths & stats
number: "S3"
subtitle: Regression is how you relate an outcome to one or more predictors, and the generalized linear model (GLM) is the one framework that covers nearly all of it. Learn it once and differential expression, logistic classifiers and survival models stop looking like three separate things and start looking like the same thing with different settings.
notebook: regression_glm.ipynb
time: About 2 hours
needs: Primers S1 and S2. Comfort with algebra and Python.
prev: ../s2-significance/index.html
prev_title: S2 · Significance and p-values
next: ../../bioinformatics/01-sequences/index.html
next_title: On to Part 1 · Bioinformatics
---

A t-test compares two groups. But what if you want to ask "how does this gene change with drug dose, controlling for age and sex?" or "predict tumour vs normal from expression" or "which genes change between conditions, with the right count model?" All of these are **regression**, and all of them are the same underlying tool: the **generalized linear model**. This primer builds up from fitting a straight line to the GLM, and shows how it powers the differential-expression and survival analyses you'll meet later. Once it clicks, a huge amount of the field collapses into one idea.

:::prereq
<ul>
<li><b>Primer S1</b>: distributions, especially Normal, Poisson and negative binomial.</li>
<li><b>Primer S2</b>: p-values and confidence intervals, you'll read them off regression tables here.</li>
<li><b>Maths</b>: algebra, the equation of a line, and the idea of a logarithm. No matrix calculus required, we lean on the library.</li>
<li><b>Programming</b>: basic Python and <code>pandas</code> dataframes.</li>
</ul>
:::

:::tools
<b>What the pros use.</b> <code>statsmodels</code> is the standard Python library for regression and GLMs, its results tables (coefficients, standard errors, p-values, confidence intervals) look like the ones in papers, and it speaks the R-style formula syntax (<code>"y ~ x + age"</code>) that statisticians use. <code>scikit-learn</code> does regression too but is built for prediction, not inference, so it hides the p-values. For <i>interpreting</i> effects you want <code>statsmodels</code>; for pure prediction you want <code>scikit-learn</code>. We use <code>statsmodels</code> here.
:::

## Linear regression: fitting a line

The starting point. You have an outcome `y` and a predictor `x`, and you believe `y` goes up (or down) roughly linearly with `x`:
$$y = a + b\,x + \text{noise}.$$
Fitting means finding the intercept `a` and slope `b` that make the line pass as close to the points as possible (smallest total squared vertical gap, "least squares"). The slope `b` is the payoff: it says how much `y` changes per one-unit change in `x`.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}
rng = np.random.default_rng(0)

# fake data: a protein level that rises with drug dose
dose = rng.uniform(0, 10, 80)
protein = 5 + 1.8 * dose + rng.normal(0, 3, 80)       # true slope is 1.8
df = pd.DataFrame({"dose": dose, "protein": protein})

# fit with statsmodels using the formula interface (reads like a sentence)
fit = smf.ols("protein ~ dose", data=df).fit()
print(fit.summary().tables[1])                          # the coefficient table
R["slope"] = f"{fit.params['dose']:.2f}"
```

The coefficient table is the thing to get comfortable reading. Each row has the estimate (`coef`), its uncertainty (`std err`), a p-value (`P>|t|`, is this coefficient different from zero?), and a 95% confidence interval. Here the `dose` slope comes out near {{slope}}, close to the true 1.8 we used, with a tiny p-value, so the dose effect is real.

```python
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df.dose, df.protein, s=20, color="#3a64c4", alpha=0.6)
xs = np.linspace(0, 10, 100)
ax.plot(xs, fit.params["Intercept"] + fit.params["dose"] * xs, color="#c2416b", lw=2,
        label=f"fit: protein = {fit.params['Intercept']:.1f} + {fit.params['dose']:.2f}·dose")
ax.set_xlabel("drug dose"); ax.set_ylabel("protein level"); ax.legend(); ax.set_title("Linear regression: a line through the data")
save_fig("linreg"); plt.show()
```

![Figure S3-1. A linear regression line through dose-response data. The slope (1.8 per dose unit) is the number you care about, and the confidence interval around it tells you how sure to be. Everything else in this primer is a twist on this picture.](images/linreg.png)

## More than one predictor: controlling for things

Real questions have confounders. Maybe older patients both take higher doses and have higher protein anyway, so some of the "dose effect" is really an age effect. Multiple regression handles this: put both predictors in, and each coefficient is the effect of that variable **holding the others fixed**. This is what "controlling for age" means, and it's one of the most useful ideas in all of statistics.

```python
age = rng.uniform(30, 80, 80)
protein2 = 5 + 1.8 * dose + 0.2 * age + rng.normal(0, 3, 80)   # age also matters
df2 = pd.DataFrame({"dose": dose, "age": age, "protein": protein2})
fit2 = smf.ols("protein ~ dose + age", data=df2).fit()
print(fit2.summary().tables[1])
# the dose coefficient is now "the dose effect, for patients of the same age"
```

## The leap: when the outcome isn't a Normal number

Linear regression assumes `y` is a continuous Normal-ish quantity (primer S1). But biology throws other kinds of outcomes at you:

- **Yes/no**: tumour or normal, responder or not. You can't fit a straight line to a 0/1 outcome.
- **Counts**: reads per gene, mutations per sample. These are non-negative whole numbers with the variance behaviour of primer S1.

The **generalized linear model** extends regression to all of these with one trick. You keep a linear predictor `a + b·x`, but you connect it to the outcome's *mean* through a **link function**, and you pick the outcome's distribution to match the data type. Three settings cover almost everything:

| Outcome type | Distribution | Link | Name you'll hear |
|---|---|---|---|
| Continuous | Normal | identity | linear regression |
| Yes/no | Binomial | logit (log-odds) | logistic regression |
| Counts | Poisson / Neg. binomial | log | Poisson / NB regression |

## Logistic regression: predicting yes/no

For a 0/1 outcome you model the **log-odds** as linear in your predictors. The fitted model gives a probability between 0 and 1, and each coefficient, exponentiated, is an **odds ratio**. This is the workhorse of clinical prediction and a baseline classifier in machine learning (chapter 8).

```python
# does a tumour-marker gene predict whether a sample is tumour (1) or normal (0)?
marker = np.concatenate([rng.normal(2, 1, 100), rng.normal(5, 1.3, 100)])   # normal vs tumour
label = np.concatenate([np.zeros(100), np.ones(100)])
dfl = pd.DataFrame({"marker": marker, "tumour": label})
logit = smf.logit("tumour ~ marker", data=dfl).fit(disp=0)
print(logit.summary().tables[1])
odds_ratio = np.exp(logit.params["marker"])
print(f"\nodds ratio per unit of marker = {odds_ratio:.2f}  (>1 means higher marker -> more likely tumour)")

fig, ax = plt.subplots(figsize=(7, 3.8))
xs = np.linspace(marker.min(), marker.max(), 100)
prob = logit.predict(pd.DataFrame({"marker": xs}))
ax.scatter(marker, label, s=15, alpha=0.4, color="#3a64c4")
ax.plot(xs, prob, color="#c2416b", lw=2, label="P(tumour) from logistic fit")
ax.set_xlabel("marker gene level"); ax.set_ylabel("tumour (0/1) / probability"); ax.legend()
ax.set_title("Logistic regression: an S-curve for a yes/no outcome")
save_fig("logistic"); plt.show()
R["or"] = f"{odds_ratio:.2f}"
```

![Figure S3-2. Logistic regression fits an S-shaped probability curve to a yes/no outcome instead of a straight line. As the marker rises, the predicted probability of "tumour" smoothly climbs toward 1. The slope becomes an odds ratio, here about one marker unit multiplies the odds of tumour by that factor.](images/logistic.png)

## Count regression: this is what DESeq2 does

Now the one that matters most for genomics. To ask "is this gene's count different between two conditions?", you fit a GLM to the counts with a **log link** and a **negative-binomial** distribution (primer S1, for the overdispersion). The model is
$$\log(\text{mean count}) = a + b\cdot(\text{condition}).$$
The coefficient `b` is the **log fold-change** between conditions, and its p-value is your differential-expression test. That's it. DESeq2 and edgeR fit exactly this model for every gene; their cleverness is in estimating the dispersion well with few replicates, but the core is a negative-binomial GLM you can run yourself.

```python
import statsmodels.api as sm
# counts for ONE gene across 6 control and 6 treated samples (treated is ~2.5x higher)
counts = np.array([42, 38, 55, 47, 40, 51,      # control
                   120, 98, 135, 110, 128, 102]) # treated
condition = np.array([0]*6 + [1]*6)              # 0 = control, 1 = treated
design = sm.add_constant(condition)              # design matrix: intercept + condition column

# negative-binomial GLM: the industry-standard model for a gene's counts
nb = sm.GLM(counts, design, family=sm.families.NegativeBinomial(alpha=0.1)).fit()
log2fc = nb.params[1] / np.log(2)                # convert natural-log coefficient to log2 fold-change
print(nb.summary().tables[1])
print(f"\nlog2 fold-change (treated vs control) = {log2fc:.2f}  -> {2**log2fc:.1f}x higher")
print(f"p-value for the difference = {nb.pvalues[1]:.2e}")
R["l2fc"] = f"{log2fc:.2f}"; R["fold"] = f"{2**log2fc:.1f}"
```

The GLM reports the treated group is about {{fold}}× higher (log2 fold-change {{l2fc}}) with a small p-value. Run this for every gene, apply the Benjamini-Hochberg correction from primer S2, and you've built the core of a differential-expression pipeline, which is exactly what chapter 6 does on real tumours.

## Survival is a GLM-shaped model too

Chapter 21's **Cox model** fits the same mould: a linear predictor `b·x` connected to the **hazard** (instantaneous risk of death). Its coefficient, exponentiated, is a **hazard ratio**, the direct analogue of the odds ratio and the fold-change. Different outcome (time-to-event), same machinery: a linear combination of predictors, a link to the quantity of interest, coefficients fit by maximum likelihood and read off a table with p-values and confidence intervals.

:::idea
Here's the whole point in one breath. Pick a distribution for your outcome (primer S1), connect its mean to a line `a + b·x` through a link function, and fit by maximum likelihood. Change the distribution and link, and the *same* framework becomes a t-test, linear regression, logistic classification, count/differential-expression testing, or survival analysis. Once you see that, you stop memorising separate recipes and start choosing the two settings, distribution and link, that match your data. That's what a statistician is doing when they "fit a model".
:::

## Reading any regression table

Every model above prints the same kind of table, and reading it is a real job skill:

- **coef**: the estimated effect. For linear it's "change in y per unit x"; for logistic, exponentiate for an odds ratio; for count GLM, it's a log fold-change; for Cox, exponentiate for a hazard ratio.
- **std err**: how uncertain that estimate is.
- **P>|z|**: the p-value, is this effect different from zero? (Apply S2's multiple-testing correction when you have many.)
- **[0.025  0.975]**: the 95% confidence interval. If it excludes zero (or 1 after exponentiating), the effect is "significant". The width tells you how precise it is, which matters as much as the point estimate.

## Summary

| Idea | One line |
|---|---|
| Linear regression | fit y = a + b·x; slope = effect per unit |
| Multiple regression | each coefficient is an effect "holding others fixed" |
| GLM | linear predictor + link function + a distribution for y |
| Logistic regression | yes/no outcome; coefficient → odds ratio |
| Count (NB) regression | counts; coefficient → log fold-change; the DESeq2 core |
| Cox model | survival; coefficient → hazard ratio |
| Reading the table | coef, std err, p-value, confidence interval |

:::check
1. In `y = a + b·x`, what does the slope `b` tell you? *(How much y changes per one-unit increase in x.)*
2. What does putting `age` into a regression alongside `dose` let you say about the dose coefficient? *(It's the dose effect for patients of the same age, i.e. controlling for age.)*
3. What two choices turn plain regression into a GLM for your data type? *(The distribution of the outcome and the link function.)*
4. In a negative-binomial GLM of gene counts, what is the condition coefficient (after converting)? *(The log fold-change between conditions; its p-value is the DE test.)*
5. A logistic coefficient exponentiates to 3.0. A Cox coefficient exponentiates to 0.5. Interpret each. *(Odds of the outcome triple per unit; hazard of death halves per unit.)*
:::

:::exercise
Build a mini differential-expression test. (a) Simulate counts for 300 genes across 5 control and 5 treated samples, where 30 genes are truly up in treated and the rest are unchanged, all overdispersed (use a negative binomial, primer S1). (b) For each gene, fit a negative-binomial GLM with `statsmodels` and pull out the condition p-value and log2 fold-change. (c) Correct the p-values with Benjamini-Hochberg (primer S2) and call hits at FDR < 0.05. (d) Report how many of your 30 true genes you found and how many false hits you made, and compare against just using a t-test on the raw counts. Which is better, and why?
:::

<details><summary>Solution sketch</summary>

```python
from statsmodels.stats.multitest import multipletests
from scipy import stats as st
n_genes, n_rep = 300, 5
cond = np.array([0]*n_rep + [1]*n_rep); design = sm.add_constant(cond)
base = rng.uniform(20, 200, n_genes)
true_up = np.zeros(n_genes, bool); true_up[:30] = True
def nb_counts(mu, phi=0.2, size=1):
    r = 1/phi; return rng.negative_binomial(r, r/(r+mu), size)
pvals, l2fcs = [], []
for g in range(n_genes):
    mu_ctrl = base[g]; mu_trt = base[g] * (3.0 if true_up[g] else 1.0)
    c = np.concatenate([nb_counts(mu_ctrl, size=n_rep), nb_counts(mu_trt, size=n_rep)]).astype(float)
    try:
        m = sm.GLM(c, design, family=sm.families.NegativeBinomial(alpha=0.2)).fit()
        pvals.append(m.pvalues[1]); l2fcs.append(m.params[1]/np.log(2))
    except Exception:
        pvals.append(1.0); l2fcs.append(0.0)
hits = multipletests(pvals, 0.05, "fdr_bh")[0]
print(f"NB-GLM: found {(hits & true_up).sum()}/30 true, {(hits & ~true_up).sum()} false")
```

The negative-binomial GLM finds most of the 30 true genes with few false positives, because it models the count distribution correctly and the coefficient p-value is a proper test. A t-test on the raw counts does worse: it assumes Normal data and equal spread, so it both misses real genes (the counts are skewed) and flags noise as significant (it underestimates the variance of big-count genes). This is the concrete reason the field standardised on count-based GLMs, and the whole point of this primer: match the model to the data, and the same regression machinery that fit a line now does genomics-grade differential expression.

</details>
