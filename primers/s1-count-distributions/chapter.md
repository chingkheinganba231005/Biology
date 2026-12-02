---
title: "Probability for counts: Binomial, Poisson, Negative Binomial"
label: Primers · Maths & stats
number: "S1"
subtitle: Most data in genomics is counts, reads landing in a gene, mutations in a genome, molecules in a cell. Counts are whole numbers that come out of a random process, so you need the right probability distribution to reason about them. This primer builds up three of them, ending with the negative binomial that every RNA-seq tool is built on.
notebook: count_distributions.ipynb
time: About 90 minutes
needs: Comfort with basic algebra and a bit of Python. No probability assumed.
prev: ../../index.html
prev_title: Course home
next: ../s2-significance/index.html
next_title: S2 · Significance and p-values
---

A lot of the course asks "is this count bigger than that count, for real, or is it just noise?" You can't answer that without a model of how much a count jumps around by chance. This primer gives you that model. We start from coin flips and end at the distribution that RNA-seq differential expression (chapter 6), single-cell data (chapter 7) and mutation counting (chapter 20) all rely on. If you've seen the negative binomial mentioned and had no idea where it came from, this is the chapter that fixes it.

:::prereq
You need almost nothing to read this:
<ul>
<li><b>Maths</b>: basic algebra, and the idea of an average (mean) and how spread out numbers are (variance). That's it, no calculus.</li>
<li><b>Programming</b>: enough Python to read a few lines. We use <code>numpy</code> for arrays and <code>scipy.stats</code> for the distributions.</li>
</ul>
Everything about probability itself is built from scratch here.
:::

:::tools
<b>What the pros use, and what we use.</b> Working biologists reach for <code>scipy.stats</code> (every distribution you'll meet, plus random sampling and fitting) and <code>statsmodels</code> (models built on these distributions). Both are the real deal, used in published pipelines, so that's exactly what we use. The heavy RNA-seq packages like DESeq2 (R) and pydeseq2 (Python) are just these ideas wrapped up with extra bookkeeping.
:::

## A count is the result of many small chances

Say you sequence a sample and get 10 million reads. Each read has some small chance of coming from gene A. The number of reads you end up assigning to gene A is a count, and it's random: run the experiment again and you'd get a slightly different number. To know whether gene A's count is "really" higher in cancer than in healthy tissue, you first need to know how much that number wobbles on its own.

The three distributions below answer that, each one a bit more realistic than the last.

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
rng = np.random.default_rng(0)      # a seeded random generator, so results are reproducible
```

## Binomial: counting successes in a fixed number of tries

The simplest count. You do something `n` times, and each time it "succeeds" with probability `p`, independently. The number of successes follows the **binomial distribution**. Classic example: flip a coin 20 times, how many heads? In biology: you have `n` reads, each lands in gene A with probability `p`, how many land in A?

Its mean is `n·p` (makes sense: 20 flips, p=0.5, expect 10 heads) and its variance is `n·p·(1−p)`.

```python
n, p = 20, 0.3                       # 20 tries, each succeeds 30% of the time
k = np.arange(0, 21)                 # possible counts: 0,1,2,...,20
pmf = stats.binom.pmf(k, n, p)       # P(exactly k successes) for each k

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(k, pmf, color="#3a64c4")
ax.axvline(n * p, color="#c2416b", ls="--", label=f"mean = n·p = {n*p:.0f}")
ax.set_xlabel("number of successes (k)"); ax.set_ylabel("probability")
ax.set_title("Binomial: 20 tries, 30% success each"); ax.legend()
save_fig("binomial"); plt.show()
print(f"mean {stats.binom.mean(n, p):.1f}, variance {stats.binom.var(n, p):.2f}")
```

![Figure S1-1. The binomial distribution for 20 tries at 30% success. The counts cluster around the mean of 6. This is the distribution of "how many out of a fixed number", and it's the honest starting point for read counts, each of a fixed number of reads either lands in your gene or doesn't.](images/binomial.png)

## Poisson: when there are many tries and each is rare

In sequencing, `n` is huge (millions of reads) and `p` is tiny (one gene out of twenty thousand). When that happens, the binomial turns into something simpler: the **Poisson distribution**. It describes counts of rare events over a large opportunity: reads per gene, mutations per megabase, radioactive decays per second.

The Poisson has one number, its rate `λ` (lambda), and a property that matters a lot: **its mean and its variance are both equal to λ.** So if you believe your counts are Poisson, seeing a mean of 100 tells you the variance should also be about 100, and the standard deviation about 10.

```python
lam = 6                              # average count (same ballpark as the binomial above)
k = np.arange(0, 20)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(k - 0.2, stats.binom.pmf(k, 2000, 6/2000), width=0.4, color="#3a64c4", label="binomial (n=2000, small p)")
ax.bar(k + 0.2, stats.poisson.pmf(k, lam), width=0.4, color="#1f8a4c", label="Poisson (λ=6)")
ax.set_xlabel("count"); ax.set_ylabel("probability"); ax.legend()
ax.set_title("With many rare tries, binomial ≈ Poisson")
save_fig("poisson"); plt.show()
print(f"Poisson λ=6: mean {stats.poisson.mean(lam):.1f}, variance {stats.poisson.var(lam):.1f}  (they're equal)")
```

![Figure S1-2. A binomial with many tries and a small success probability (blue) sits right on top of the Poisson (green). This is why read counts are often modelled as Poisson: millions of reads, each with a tiny chance of landing in any one gene.](images/poisson.png)

:::idea
The "mean equals variance" rule is the whole reason the Poisson is sometimes not enough. It's a strong claim: it says once you know the average count, you know exactly how noisy it is. For a pure technical process (the sequencer sampling reads) that's roughly true. But biology adds its own variability on top, and that breaks the rule, which is where the next distribution comes in.
:::

## The problem: real counts are more spread out than Poisson

Here's the catch that trips up every beginner. If you take several biological replicates (say five tumours of the same type) and look at one gene, the counts vary more than Poisson says they should. Two tumours called "the same subtype" still differ genetically, in their environment, in how that gene happens to be regulated that day. That extra wobble is real biology, not a sequencing artifact, and it makes the variance bigger than the mean. We call this **overdispersion**.

Let's see it. We'll simulate counts that have biological variability baked in, then check whether the variance really does exceed the mean.

```python
# simulate one gene across 300 "replicate" samples, WITH biological variability.
# step 1: each sample has its own true expression level, drawn from a spread (gamma distribution).
# step 2: given that level, the observed count is Poisson. This two-step process is exactly
#         what produces a negative binomial, and it mimics how real samples differ.
mean_level = 50
true_levels = rng.gamma(shape=2.0, scale=mean_level / 2.0, size=300)   # biological variability
counts = rng.poisson(true_levels)                                       # then technical sampling

print(f"observed mean     = {counts.mean():.1f}")
print(f"observed variance = {counts.var():.1f}")
print(f"Poisson would say variance ≈ mean = {counts.mean():.1f}")
print(f"ratio variance/mean = {counts.var()/counts.mean():.1f}   (Poisson = 1; bigger = overdispersed)")
R["vmr"] = f"{counts.var()/counts.mean():.1f}"
```

The variance comes out several times larger than the mean. If you'd assumed Poisson, you'd think your counts were far more precise than they really are, and you'd call differences "significant" that are just normal biological spread. That's a classic way to get a result that doesn't replicate.

## Negative Binomial: Poisson plus biological spread

The fix is the **negative binomial** (NB). You can think of it exactly the way we simulated above: a Poisson whose rate itself varies from sample to sample. It keeps the "counts are whole numbers from a random process" idea but adds a second knob, the **dispersion** (often written `φ` or `α`), that controls the extra spread.

Its variance has a simple, memorable form:
$$\text{variance} = \text{mean} + \phi \cdot \text{mean}^2.$$
When `φ = 0` you get the Poisson back (variance = mean). As `φ` grows, the counts spread out more. That `mean²` term is why highly expressed genes are so much noisier in absolute terms.

```python
# fit a negative binomial to our simulated counts and compare both models
mu = counts.mean()
# method-of-moments estimate of dispersion from variance = mu + phi*mu^2
phi = (counts.var() - mu) / mu**2
# scipy parametrises NB by (r, p); convert from (mu, phi):
r = 1 / phi                          # "number of failures" shape parameter
p_nb = r / (r + mu)                  # success probability
k = np.arange(0, counts.max() + 1)

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.hist(counts, bins=k, density=True, color="#b7a7d9", label="simulated biological counts")
ax.plot(k, stats.poisson.pmf(k, mu), "o-", color="#c2416b", ms=3, label=f"Poisson (variance={mu:.0f})")
ax.plot(k, stats.nbinom.pmf(k, r, p_nb), "o-", color="#1f8a4c", ms=3, label=f"Negative binomial (φ={phi:.2f})")
ax.set_xlabel("count"); ax.set_ylabel("probability"); ax.legend()
ax.set_title("Poisson is too narrow; the negative binomial fits")
save_fig("nbinom"); plt.show()
R["phi"] = f"{phi:.2f}"
```

![Figure S1-3. The simulated counts (bars) are much wider than the Poisson (red) predicts; the negative binomial (green), with its dispersion parameter, matches them. This single picture is why DESeq2 and edgeR, the standard RNA-seq tools, use the negative binomial and not the Poisson.](images/nbinom.png)

So when chapter 6 says "RNA-seq uses the negative binomial", this is what it means: counts plus a dispersion that soaks up biological variability. The dispersion we estimated here is {{phi}}, and the whole job of a tool like DESeq2 is to estimate that dispersion well for every gene (even with only a few replicates) and then test for differences using it.

## One more: the Normal, for continuous things

Counts are whole numbers, so they get the distributions above. But plenty of biological quantities are continuous: a protein's concentration, a tumour's size, a log-transformed expression value. Those usually get the **Normal** (Gaussian) bell curve. There's a deep reason it shows up everywhere, the **central limit theorem**: add up lots of small independent effects and the total tends toward a Normal, whatever the pieces looked like.

```python
# add up many small random effects and watch a bell curve appear
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, n_effects in zip(axes, [1, 3, 30]):
    totals = rng.uniform(-1, 1, (20000, n_effects)).sum(axis=1)   # sum of n_effects uniform shocks
    ax.hist(totals, bins=50, density=True, color="#8a3fae")
    ax.set_title(f"sum of {n_effects} small effect{'s' if n_effects>1 else ''}"); ax.set_yticks([])
save_fig("clt"); plt.show()
```

![Figure S1-4. Add one random effect and you get a flat shape; add thirty and a Normal bell curve emerges. This is the central limit theorem, and it's why averages, measurement errors, and sums of many genes' contributions are so often Normal, which lets you use t-tests and linear regression on them (primers S2 and S3).](images/clt.png)

A common trick ties these together: take the **log** of skewed count data and it often becomes roughly Normal, so you can use the simpler Normal-based methods (t-tests, PCA, linear regression) on `log(counts)`. The course does this often. Just remember it's an approximation, for the real count model you go back to the negative binomial.

## Which distribution, when?

```python
import pandas as pd
guide = pd.DataFrame({
    "Use this": ["Binomial", "Poisson", "Negative binomial", "Normal"],
    "When your data is": ["successes out of a fixed number of tries",
                          "counts of rare events, no extra biological spread",
                          "counts WITH biological variability (overdispersed)",
                          "continuous measurements, or log-counts"],
    "Mean / variance": ["np / np(1−p)", "λ / λ (equal)", "μ / μ+φμ²", "μ / σ² (separate)"],
    "Shows up in": ["read-in-gene yes/no, allele counts",
                    "idealised read counts, sequencing depth",
                    "RNA-seq, single-cell, mutation counts",
                    "protein levels, sizes, log-expression"],
})
print(guide.to_string(index=False))
```

## Summary

| Distribution | One line |
|---|---|
| Binomial | successes in a fixed number of independent tries; mean np |
| Poisson | rare events over a big opportunity; variance = mean |
| Overdispersion | real counts vary more than the mean (biology) |
| Negative binomial | Poisson + dispersion; variance = mean + φ·mean²; the RNA-seq model |
| Normal | continuous data and log-counts; central limit theorem |
| Log trick | log(counts) is roughly Normal, so simpler methods apply |

:::check
1. A gene has mean count 100. If the counts were Poisson, what's the standard deviation? *(√100 = 10.)*
2. You measure a gene across replicates and find variance = 400 with mean = 100. Poisson or negative binomial? *(Negative binomial: variance (400) is much bigger than the mean (100), so it's overdispersed.)*
3. In "variance = mean + φ·mean²", what does φ = 0 give you? *(The Poisson, variance = mean.)*
4. Why is the negative binomial, not the Poisson, the standard for RNA-seq? *(Biological replicates add variability, so counts are overdispersed; the NB's dispersion parameter captures that extra spread.)*
5. Why can you often use a t-test on log-expression values? *(Logging skewed counts makes them roughly Normal, and the central limit theorem backs the Normal for sums/averages.)*
:::

:::exercise
Feel the dispersion. (a) Simulate one gene's counts across 500 samples for three dispersions: φ = 0 (Poisson), φ = 0.1, and φ = 0.5, all with mean 80. (b) For each, print the variance-to-mean ratio and overlay the histograms. (c) You should see the spread widen as φ grows while the mean stays put. (d) In a sentence, explain what a wrongly-assumed Poisson (φ = 0) would do to your confidence that two groups differ, when the truth is φ = 0.5.
:::

<details><summary>Solution sketch</summary>

```python
mu = 80
for phi in [0.0, 0.1, 0.5]:
    if phi == 0:
        c = rng.poisson(mu, 500)
    else:
        r = 1 / phi
        c = rng.negative_binomial(r, r / (r + mu), 500)    # numpy's NB, same (r,p) idea
    print(f"φ={phi}: mean {c.mean():.0f}, variance {c.var():.0f}, ratio {c.var()/c.mean():.1f}")
```

As φ climbs from 0 to 0.5 the variance-to-mean ratio climbs from about 1 to several, so the counts scatter much more widely even though the average is fixed at 80. If you assumed Poisson (φ = 0) when the real dispersion was 0.5, you'd think each count was far more precise than it is. Group averages that differ only because of normal biological spread would look convincingly different, and you'd report false positives that vanish when someone repeats the experiment. That's the practical cost of using the wrong distribution, and the reason real tools spend most of their effort estimating dispersion carefully.

</details>
