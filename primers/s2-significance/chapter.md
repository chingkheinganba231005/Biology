---
title: "Significance: t-tests, p-values and the multiple-testing trap"
label: Primers · Maths & stats
number: "S2"
subtitle: How do you decide a difference is real and not luck? This primer builds the t-test and the p-value from the ground up, shows exactly what a p-value does and does not tell you, and then explains the mistake that quietly ruins genomics papers, testing thousands of genes at once, and the false-discovery-rate fix that every pipeline uses.
notebook: significance.ipynb
time: About 90 minutes
needs: Primer S1 (distributions). Basic algebra and Python.
prev: ../s1-count-distributions/index.html
prev_title: S1 · Probability for counts
next: ../s3-regression-glm/index.html
next_title: S3 · Regression and the GLM
---

You've measured a gene in 50 tumours and 50 healthy samples. The tumour average is higher. Is the gene really different, or did you just get a lucky draw? Every result in the course rests on answering that honestly. This primer builds the standard tool for it, the t-test, explains the p-value it produces (the single most misunderstood number in science), and then tackles the problem that makes genomics special: you're not testing one gene, you're testing twenty thousand, and that changes everything.

:::prereq
<ul>
<li><b>Primer S1</b>: you should know what a distribution is, and have met the Normal bell curve.</li>
<li><b>Maths</b>: mean, variance, standard deviation, and square roots. No calculus.</li>
<li><b>Programming</b>: basic Python. We use <code>scipy.stats</code> for the tests and <code>statsmodels</code> for the multiple-testing correction.</li>
</ul>
:::

:::tools
<b>What the pros use.</b> <code>scipy.stats</code> has every standard test (<code>ttest_ind</code>, <code>mannwhitneyu</code>, <code>wilcoxon</code>, and so on). For correcting many tests at once, <code>statsmodels.stats.multitest.multipletests</code> is the standard function, it does Bonferroni, Benjamini-Hochberg and more in one line. RNA-seq tools like DESeq2 apply exactly this Benjamini-Hochberg step at the end. We use the real functions, and also build the t-test and the correction by hand once so you know what's inside.
:::

## The question behind every test

Here's the logic, and it's a bit backwards on purpose. You want to argue a difference is real. So you start by assuming the opposite, that there's **no** difference (the "null hypothesis"), and ask: if nothing were going on, how often would I see a difference this big just by chance? If the answer is "almost never", you reject the no-difference assumption. That "how often by chance" number is the **p-value**.

A p-value is not the probability your result is a fluke, and it's not the probability the null is true. It's this and only this: **if the null hypothesis were true, the probability of seeing data at least this extreme.** Hold onto that sentence; we'll make it concrete.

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
rng = np.random.default_rng(0)
```

## The t-test, built from its pieces

The **t-test** compares the averages of two groups. The idea is simple: take the difference in means, then judge it against how noisy that difference is. A gap of 2 units is impressive if the data barely wobbles, and meaningless if it's all over the place. The **t statistic** is exactly that ratio:
$$t = \frac{\text{difference in means}}{\text{noise in that difference}}.$$
A big `|t|` means the gap is large compared to the noise. We then convert `t` into a p-value using the **t distribution**, which describes how big `t` gets by chance when there's no real difference.

```python
# two groups: a treated group that really is a bit higher, and a control group
control = rng.normal(10.0, 2.0, 40)      # mean 10, sd 2
treated = rng.normal(11.3, 2.0, 40)      # mean 11.3, truly different

# --- build the t statistic by hand so you see every piece ---
m1, m2 = treated.mean(), control.mean()
n1, n2 = len(treated), len(control)
# pooled estimate of the shared standard deviation
sp = np.sqrt(((n1-1)*treated.var(ddof=1) + (n2-1)*control.var(ddof=1)) / (n1+n2-2))
se = sp * np.sqrt(1/n1 + 1/n2)           # standard error of the difference in means
t_manual = (m1 - m2) / se                # the t statistic
df = n1 + n2 - 2                          # degrees of freedom
p_manual = 2 * stats.t.sf(abs(t_manual), df)   # two-sided p-value from the t distribution

# --- the one-liner the pros actually use ---
t_scipy, p_scipy = stats.ttest_ind(treated, control)

print(f"by hand : t = {t_manual:.2f}, p = {p_manual:.4f}")
print(f"scipy   : t = {t_scipy:.2f}, p = {p_scipy:.4f}")   # identical
R["p_example"] = f"{p_scipy:.4f}"
```

The hand-built t and the `scipy` one-liner agree exactly, now you know what `ttest_ind` is doing. The p-value here is {{p_example}}: if these two groups really had the same mean, you'd see a gap this big only that fraction of the time. Small, so you'd call the difference real.

## Watch what a p-value actually does

The cleanest way to understand p-values is to look at thousands of them at once. Two experiments: one where the groups are genuinely identical (the null is true), and one where they really differ. Look at the distribution of p-values each produces.

```python
p_null, p_real = [], []
for _ in range(5000):
    a = rng.normal(10, 2, 30); b = rng.normal(10, 2, 30)          # NO real difference
    p_null.append(stats.ttest_ind(a, b).pvalue)
    a = rng.normal(10, 2, 30); b = rng.normal(11.2, 2, 30)        # a REAL difference
    p_real.append(stats.ttest_ind(a, b).pvalue)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
a1.hist(p_null, bins=20, color="#8aa0c8"); a1.axvline(0.05, color="#c23a4f", ls="--")
a1.set_title("No real difference"); a1.set_xlabel("p-value"); a1.set_ylabel("count")
a2.hist(p_real, bins=20, color="#5b3a8c"); a2.axvline(0.05, color="#c23a4f", ls="--")
a2.set_title("A real difference"); a2.set_xlabel("p-value")
save_fig("pdist"); plt.show()
print(f"when null is TRUE, {np.mean(np.array(p_null) < 0.05):.1%} of p-values fall below 0.05")
R["null_rate"] = f"{np.mean(np.array(p_null) < 0.05):.0%}"
```

![Figure S2-1. Left: when there's no real difference, p-values are spread evenly from 0 to 1, and about 5% land below 0.05 anyway. Right: when there's a real difference, p-values pile up near zero. The flat null distribution is the key fact behind everything that follows.](images/pdist.png)

Look hard at the left panel. When nothing is going on, p-values are **flat**, every value from 0 to 1 is equally likely, so {{null_rate}} of them fall below 0.05 purely by chance. A p-value cutoff of 0.05 means you accept a 5% false-alarm rate on each test. For one test, fine. For twenty thousand, that 5% becomes a disaster.

## The trap: twenty thousand tests at once

This is the single most important idea in genomics statistics, and the one beginners miss. Run an RNA-seq study and you test every gene, 20,000 of them. Suppose, worst case, **not a single gene is truly different**. You'd still expect 5% of 20,000 = **1,000 genes** to come out "significant" at p < 0.05, all of them false. A list of 1,000 exciting hits, every one a mirage.

```python
n_genes = 20000
# simulate a study where NO gene is truly different between the two groups
pvals = np.array([stats.ttest_ind(rng.normal(0, 1, 10), rng.normal(0, 1, 10)).pvalue
                  for _ in range(n_genes)])
false_hits = (pvals < 0.05).sum()
print(f"genes truly different: 0")
print(f"genes with p < 0.05 anyway: {false_hits:,}  (all false positives)")
R["false_hits"] = f"{false_hits:,}"
```

{{false_hits}} "significant" genes, and we built the data so that none of them are real. If you reported those, you'd be reporting pure noise. This is why you cannot use a raw p < 0.05 cutoff when testing many things. You have to correct.

## The fix: control the false-discovery rate

Two ways to correct, and the difference matters.

**Bonferroni** is the strict one: divide your cutoff by the number of tests (0.05 / 20000). It controls the chance of *even one* false positive. That's often too harsh for genomics, where you're happy to accept a few false hits in exchange for finding the real ones.

**Benjamini-Hochberg (BH)** controls the **false-discovery rate (FDR)**: the fraction of your reported hits that are false. If you set FDR < 0.05, you're saying "I'm fine with about 5% of my hit list being wrong." This is the standard in RNA-seq, GWAS, proteomics, essentially all of genomics. The corrected p-values it produces are called **q-values**.

```python
from statsmodels.stats.multitest import multipletests

# make a realistic mix: 19,500 null genes and 500 that are truly different
null_p = np.array([stats.ttest_ind(rng.normal(0,1,10), rng.normal(0,1,10)).pvalue for _ in range(19500)])
real_p = np.array([stats.ttest_ind(rng.normal(0,1,10), rng.normal(1.6,1,10)).pvalue for _ in range(500)])
all_p = np.concatenate([null_p, real_p])
is_real = np.concatenate([np.zeros(19500, bool), np.ones(500, bool)])

# the standard one-liner: Benjamini-Hochberg FDR correction
reject, qvals, _, _ = multipletests(all_p, alpha=0.05, method="fdr_bh")

raw_hits = all_p < 0.05
print(f"raw p < 0.05:        {raw_hits.sum():,} hits, of which {(raw_hits & ~is_real).sum():,} are false")
print(f"BH q < 0.05 (FDR):   {reject.sum():,} hits, of which {(reject & ~is_real).sum():,} are false")
print(f"actual false-discovery rate after BH: {(reject & ~is_real).sum() / max(reject.sum(),1):.1%}")
R["bh_hits"] = f"{reject.sum():,}"; R["bh_fdr"] = f"{(reject & ~is_real).sum()/max(reject.sum(),1):.0%}"
```

With a raw cutoff you drown your 500 real genes in roughly a thousand false ones. After BH correction you keep most of the real hits and the false-discovery rate drops to around {{bh_fdr}}, in the neighbourhood of the 5% you asked for. BH controls the FDR *on average*, so any single run wobbles a bit around the target, but it turns an untrustworthy hit list into a trustworthy one. Whenever you see "FDR < 0.05" or "adjusted p-value" or "q-value" in a paper, this is what happened.

Here's the BH recipe by hand, so it's not a black box. Sort the p-values, and for the i-th smallest out of `m`, compare it to `(i/m)·0.05`; keep everything up to the largest one that passes.

```python
def benjamini_hochberg(pvals, alpha=0.05):
    m = len(pvals)
    order = np.argsort(pvals)                      # ranks, smallest p first
    thresholds = (np.arange(1, m + 1) / m) * alpha # the BH staircase
    passed = pvals[order] <= thresholds
    # keep everything up to the LARGEST index that passed
    cutoff = np.where(passed)[0].max() if passed.any() else -1
    keep = np.zeros(m, bool)
    if cutoff >= 0:
        keep[order[:cutoff + 1]] = True
    return keep

by_hand = benjamini_hochberg(all_p)
print(f"hand-built BH keeps {by_hand.sum():,} genes; statsmodels keeps {reject.sum():,}  (they match)")
```

## Two traps worth naming

:::trap
<b>Significant is not the same as important.</b> With a big enough sample, a tiny, useless difference becomes "significant" (p tiny) because the noise shrinks. Always look at the <i>effect size</i> (how big the difference actually is, e.g. the log fold-change), not just the p-value. A gene with a 1.01-fold change at p = 10⁻²⁰ is statistically certain and biologically pointless.
:::

:::trap
<b>Don't go fishing.</b> If you try 20 analyses and report the one that hit p < 0.05, you've secretly done 20 tests and your real false-alarm rate is way above 5%. This is "p-hacking". Decide your analysis before you look, and correct for every test you ran. The whole multiple-testing machinery above only works if you count <i>all</i> the tests, not just the ones that worked.
:::

## When the t-test's assumptions don't hold

The t-test assumes roughly Normal data (primer S1). For skewed data or small samples, use a **non-parametric** test that only looks at ranks: `scipy.stats.mannwhitneyu` (two independent groups) or `wilcoxon` (paired). For count data specifically, you don't t-test raw counts at all, you use a negative-binomial model (primer S3 and chapter 6). Picking the right test for the data type is half of doing statistics well.

```python
# a quick example: Mann-Whitney makes no Normal assumption
a = rng.exponential(2, 30); b = rng.exponential(3, 30)   # skewed data
print(f"t-test p         = {stats.ttest_ind(a, b).pvalue:.3f}")
print(f"Mann-Whitney p   = {stats.mannwhitneyu(a, b).pvalue:.3f}   (safer for skewed data)")
```

## Summary

| Idea | One line |
|---|---|
| Null hypothesis | assume no difference, then see if the data is surprising |
| p-value | if the null were true, chance of data this extreme |
| t statistic | (difference in means) ÷ (its noise) |
| p-values under the null | flat from 0 to 1; 5% below 0.05 by chance |
| Multiple testing | 20,000 tests at p<0.05 ⇒ ~1,000 false hits |
| Bonferroni | strict: controls any false positive (0.05/m) |
| Benjamini-Hochberg (FDR) | the genomics standard: controls the false fraction of hits (q-value) |
| Effect size | always report how big, not just how significant |

:::check
1. State what a p-value of 0.01 means, precisely. *(If the null hypothesis were true, you'd see data this extreme 1% of the time.)*
2. You test 10,000 genes, none truly different. Roughly how many reach p < 0.05? *(About 5%, so ~500, all false positives.)*
3. What does an FDR (q-value) threshold of 0.05 promise? *(About 5% of the genes you call significant are expected to be false.)*
4. Why is Benjamini-Hochberg usually preferred over Bonferroni in genomics? *(Bonferroni controls any single false positive and is too strict; BH controls the fraction of false hits, keeping more true discoveries.)*
5. A difference is "highly significant" (p = 10⁻¹⁵) but the fold-change is 1.02. Should you care? *(Probably not: it's statistically certain but biologically trivial; check effect size.)*
:::

:::exercise
Measure the cost of not correcting. (a) Simulate a study with 5,000 genes where 200 are truly different and 4,800 are not. (b) Count the hits and the false ones using a raw p < 0.05 cutoff, then using BH FDR < 0.05. (c) For each, report the "precision" (fraction of your hits that are real) and the "recall" (fraction of the real genes you found). (d) Explain the trade-off in one paragraph: what does BH buy you, and what does it cost, and why is that trade usually worth it in genomics?
:::

<details><summary>Solution sketch</summary>

```python
null_p = np.array([stats.ttest_ind(rng.normal(0,1,8), rng.normal(0,1,8)).pvalue for _ in range(4800)])
real_p = np.array([stats.ttest_ind(rng.normal(0,1,8), rng.normal(1.8,1,8)).pvalue for _ in range(200)])
allp = np.concatenate([null_p, real_p]); real = np.concatenate([np.zeros(4800,bool), np.ones(200,bool)])
raw = allp < 0.05
bh = multipletests(allp, 0.05, "fdr_bh")[0]
for name, hit in [("raw p<0.05", raw), ("BH FDR<0.05", bh)]:
    prec = (hit & real).sum()/max(hit.sum(),1); rec = (hit & real).sum()/real.sum()
    print(f"{name}: {hit.sum()} hits, precision {prec:.0%}, recall {rec:.0%}")
```

The raw cutoff finds almost all 200 real genes (high recall) but buries them under ~240 false ones, so only about half your hit list is real (precision ~45%). BH correction throws out most of those false hits, pushing precision up toward 90% or more, at the cost of missing some of the weaker true genes (recall drops). That's the trade: BH sacrifices a few real discoveries to make the ones you report trustworthy. In genomics that's almost always the right call, because a hit list is a to-do list, every gene you follow up costs real lab time and money, so you want the list to be mostly real, not mostly noise. You'd only lean toward the looser cutoff when follow-up is cheap and missing a true hit is costly, which is rare.

</details>
