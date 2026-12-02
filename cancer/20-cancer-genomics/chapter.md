---
title: Cancer genomics and mutational signatures
label: Cancer research and capstones · Chapter 20
number: "20"
subtitle: Every cancer genome is a crime scene that records the processes that damaged it. Each mutational process, UV light, tobacco smoke, a broken repair system, leaves a characteristic fingerprint in the pattern of mutations. We build the 96-channel mutation spectrum and use matrix factorisation to pull those overlapping fingerprints apart, reading a tumour's causal history from its DNA.
notebook: cancer_genomics.ipynb
time: About 3 hours
needs: Primer S1; chapter 8; prerequisite P12
prev: ../../systems/19-tumour-evolution/index.html
prev_title: 19 · Tumour growth and evolution
next: ../21-survival/index.html
next_title: 21 · Survival analysis
---

Chapter 19 treated the tumour as an evolving population. Now we read its genome. A cancer accumulates thousands of mutations, and remarkably, the *pattern* of those mutations encodes **which processes caused them**: the particular way UV light damages DNA differs from the way tobacco smoke does, or a failed repair enzyme, or just the slow tick of time. Each leaves a reproducible **mutational signature**. This chapter extracts those signatures from raw mutation data using the unsupervised learning of chapter 8, one of modern cancer genomics' signature achievements (Alexandrov et al., 2013).

:::eli5
Imagine every burglar leaves a slightly different kind of mess. Years later you find a house ransacked by several burglars at once, the messes overlaid. Could you figure out how many burglars there were and what each one's style was, just from the combined mess? That is exactly the mutational-signatures problem: a tumour's DNA damage is the overlaid handiwork of several mutational processes (sun, smoke, ageing, broken repair), and a clever matrix trick pulls the combined pattern apart into the individual culprits and how much each contributed. The answer can tell a patient that their cancer was caused by smoking, or that it has a repair defect making it vulnerable to a specific drug.
:::

:::prereq
<ul>
<li><b>Chapter 8</b>: this chapter is unsupervised learning applied to mutations. If NMF / dimensionality reduction is hazy, skim chapter 8 first.</li>
<li><b>Maths</b>: you should be comfortable with a <b>matrix</b> as a table of numbers and the idea of writing one matrix as a product of two smaller ones. That's all "matrix factorisation" means. No eigenvalues needed.</li>
<li><b>Primer S1</b> helps for the Poisson noise we add to the simulated mutation counts.</li>
<li><b>Biology</b>: P12 (cancer biology) for drivers, passengers and mutation.</li>
</ul>
:::

:::tools
<b>What the industry uses.</b> The field-standard tool for mutational signatures is <b>SigProfiler</b> (<code>SigProfilerExtractor</code> / <code>SigProfilerAssignment</code>), which maintains the <b>COSMIC</b> signature catalogue; <b>MutationalPatterns</b> and <b>deconstructSigs</b> are the common R alternatives. Under the hood they all do the non-negative matrix factorisation we build here with <b>scikit-learn</b>'s <code>NMF</code>. We use scikit-learn so the method is transparent, and name the real tools so you know what to install for actual patient data.
:::

## The 96-channel mutation spectrum

The trick is to describe each single-base mutation not just by *what* changed (C→A, C→T, …) but by its immediate neighbours, the bases just before (5′) and after (3′). There are 6 substitution types (by convention written from the pyrimidine, C or T) and $4\times4=16$ neighbour contexts each, giving **96 channels**. A tumour's whole mutation catalogue becomes a vector of 96 counts, and different processes light up different channels.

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

SUBS = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
BASES = "ACGT"
channels = [(f, sub, t) for sub in SUBS for f in BASES for t in BASES]   # 96, substitution-major
SUB_COLORS = {"C>A": "#15bfe8", "C>G": "#000000", "C>T": "#e23b3b",
              "T>A": "#c9c9c9", "T>C": "#8fd14f", "T>G": "#f0a9c0"}

def plot_spectrum(ax, vec, title):
    for i, (f, sub, t) in enumerate(channels):
        ax.bar(i, vec[i], color=SUB_COLORS[sub], width=0.9)
    ax.set_xlim(-1, 96); ax.set_xticks([]); ax.set_title(title, fontsize=11)
    for j, sub in enumerate(SUBS):                              # coloured header bars
        ax.axvspan(j * 16 - 0.5, j * 16 + 15.5, ymin=0.98, ymax=1.0, color=SUB_COLORS[sub], clip_on=False)
    ax.set_ylabel("fraction")

print(f"{len(channels)} mutation channels, e.g. {channels[0]} ... {channels[34]} ... {channels[95]}")
```

Each channel is a triplet like (5′=A, C>T, 3′=G), meaning "a C mutated to T, with an A before and a G after". A mutation's context matters because the chemistry of damage depends on the neighbours, which is exactly what makes signatures distinguishable.

## The fingerprints of three processes

Real signatures come from the COSMIC catalogue; here we build three characteristic ones so the whole pipeline is reproducible. Each is a probability distribution over the 96 channels, peaked where its process strikes:

- **Smoking (like SBS4)**: mostly **C>A**, from bulky adducts of tobacco carcinogens, spread across contexts.
- **UV light (like SBS7)**: **C>T** at pyrimidine-neighbour sites (sun damages adjacent C/T bases).
- **Ageing / "clock" (like SBS1)**: **C>T** specifically at **CpG** sites (3′ = G), from spontaneous decay of methylated cytosine, accumulating steadily with age.

```python
def make_signature(weight, noise, seed):
    rng = np.random.default_rng(seed)
    v = np.array([weight(f, sub, t) for (f, sub, t) in channels]) + noise * rng.random(96)
    return v / v.sum()

smoking = make_signature(lambda f, s, t: 3.0 if s == "C>A" else 0.08, 0.15, 1)
uv      = make_signature(lambda f, s, t: 3.0 if (s == "C>T" and f in "CT") else 0.08, 0.1, 2)
clock   = make_signature(lambda f, s, t: 4.0 if (s == "C>T" and t == "G") else 0.05, 0.05, 3)
true_sigs = np.array([smoking, uv, clock]); sig_names = ["Smoking (C>A)", "UV (C>T)", "Ageing (CpG)"]

fig, axes = plt.subplots(3, 1, figsize=(9, 6))
for ax, sig, name in zip(axes, true_sigs, sig_names):
    plot_spectrum(ax, sig, name)
save_fig("signatures"); plt.show()
```

![Figure 20-1. Three mutational-signature fingerprints over the 96 channels, coloured by substitution type. Smoking (top) is dominated by the blue C>A block; UV (middle) and ageing (bottom) both hit the red C>T block but in different contexts, UV broadly, ageing concentrated at CpG sites. These shapes are reproducible across tumours, which is what makes them readable.](images/signatures.png)

## A real tumour is a mixture

No tumour is caused by one process. A smoker who also aged carries *both* fingerprints, added together, plus random noise. Mathematically, a patient's 96-count catalogue is $\mathbf{v} = \sum_k e_k\,\mathbf{s}_k$, a non-negative mixture of the signatures $\mathbf{s}_k$ weighted by **exposures** $e_k$. We simulate a cohort of patients, each with random exposures and a random total mutation count.

```python
rng = np.random.default_rng(0)
n_patients = 60
exposures_true = rng.dirichlet([1.0, 1.0, 1.0], n_patients)       # each patient's mix of the 3 processes
totals = rng.integers(2000, 9000, n_patients)
V = np.array([rng.poisson(totals[i] * (exposures_true[i] @ true_sigs)) for i in range(n_patients)], float)

fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
for ax, idx in zip(axes, [np.argmax(exposures_true[:, 0]), np.argmax(exposures_true[:, 1])]):
    plot_spectrum(ax, V[idx] / V[idx].sum(), f"patient {idx} (mostly {sig_names[exposures_true[idx].argmax()].split()[0]})")
save_fig("mixtures"); plt.show()
print(f"catalogue matrix V: {V.shape[0]} patients x {V.shape[1]} channels")
```

![Figure 20-2. Two simulated patient catalogues. Each is a noisy blend of the three underlying signatures; you can *guess* the dominant process by eye (a big blue block means smoking), but disentangling the exact contributions, especially of overlapping red-block signatures, needs an algorithm.](images/mixtures.png)

## Pulling the signatures apart with NMF

Here is the beautiful part. We are handed only the patient × channel matrix $V$, with *no* knowledge of the signatures or exposures, and must recover both. This is **non-negative matrix factorisation** (NMF): find non-negative matrices with $V \approx W H$, where the rows of $H$ are the recovered signatures and $W$ holds each patient's exposures. Non-negativity is essential and natural, you cannot have a negative number of mutations, and it is what makes the parts interpretable (chapter 8's unsupervised learning, in its most elegant biological application).

```python
from sklearn.decomposition import NMF
from scipy.optimize import linear_sum_assignment

model = NMF(n_components=3, init="nndsvda", max_iter=3000, random_state=0)
W = model.fit_transform(V)                       # patients x 3 exposures
H = model.components_                            # 3 x 96 signatures
H_norm = H / H.sum(1, keepdims=True)

# match recovered signatures to the true ones by cosine similarity
cos = (H_norm @ true_sigs.T) / (np.linalg.norm(H_norm, axis=1)[:, None] * np.linalg.norm(true_sigs, axis=1)[None, :])
row, col = linear_sum_assignment(-cos)
sims = [cos[r, c] for r, c in zip(row, col)]

fig, axes = plt.subplots(3, 2, figsize=(11, 6))
for k, (r, c) in enumerate(zip(row, col)):
    plot_spectrum(axes[k, 0], true_sigs[c], f"TRUE: {sig_names[c]}")
    plot_spectrum(axes[k, 1], H_norm[r], f"RECOVERED (cosine {cos[r, c]:.3f})")
save_fig("recovery"); plt.show()
R["min_sim"] = f"{min(sims):.3f}"
print("cosine similarity of each recovered signature to its true match:", [f"{s:.3f}" for s in sims])
```

![Figure 20-3. Truth (left) versus what NMF recovered (right) knowing only the mutation counts. The algorithm reconstructs all three signatures almost perfectly, including separating the two overlapping C>T signatures (UV and ageing) by their different context patterns. This is de-novo signature discovery, exactly how new mutational processes are found in real cohorts.](images/recovery.png)

Every recovered signature matches its true counterpart with cosine similarity above {{min_sim}}, from nothing but the raw counts. NMF *discovered* the mutational processes. On real data this is how previously unknown signatures were found and later linked to causes, from a cohort of catalogues alone.

::playground animations/sig_lab.html 640

The playground lets you be the mutational process: slide the exposure to smoking, UV and ageing and watch a tumour's 96-channel spectrum form, then see how overlapping signatures make the inverse problem (decomposition) genuinely hard.

## Why this matters clinically

:::idea
Mutational signatures are not just forensic curiosities, they change treatment. A signature of **defective mismatch repair** or **homologous-recombination deficiency** (the "BRCAness" signature) flags a tumour that is exquisitely sensitive to specific drugs: PARP inhibitors for HR-deficient cancers, immune-checkpoint inhibitors for mismatch-repair-deficient ones (which carry so many mutations that the immune system can see them). So reading a tumour's signatures can directly nominate a therapy. Separately, the **total mutation burden** (TMB) itself predicts response to immunotherapy, more mutations means more abnormal proteins for T-cells to recognise, which is why TMB is now a companion diagnostic. The genome's scars are a treatment guide.
:::

## Drivers versus passengers

Most of a tumour's mutations are **passengers**, random damage with no effect on growth, and signatures are built mostly from these (which is good: passengers are an unbiased record of the mutational processes). A handful are **drivers** that actually cause the cancer (the oncogenes and tumour suppressors of chapter P12). Separating the few drivers from thousands of passengers is a different problem (looking for genes mutated more often than chance across patients), and it is how the cancer gene catalogue was built. Signatures tell you the *causes*; driver analysis tells you the *mechanism*; you need both.

## Summary

| Idea | One line |
|---|---|
| 96-channel spectrum | mutations classified by type + flanking bases |
| Mutational signature | a reproducible 96-channel fingerprint of one process |
| Examples | smoking (C>A), UV (C>T), ageing (CpG C>T) |
| Mixture model | a tumour's catalogue is a non-negative sum of signatures |
| NMF | recovers signatures and exposures from counts alone |
| Clinical use | signatures nominate therapies; TMB predicts immunotherapy |
| Drivers vs passengers | signatures from passengers; drivers cause the cancer |

:::check
1. Why classify a mutation by its neighbouring bases, not just the base change? *(The damage chemistry depends on context, so processes are distinguishable only in the 96-channel space.)*
2. What do the rows of H and the matrix W represent in the NMF of a catalogue matrix? *(H rows are the signatures; W holds each patient's exposures to them.)*
3. Why is non-negativity the right constraint for this problem? *(You cannot have negative mutation counts or negative exposures; it also makes the parts interpretable as additive processes.)*
4. UV and ageing both produce C>T mutations. How does NMF tell them apart? *(By context: UV hits broad pyrimidine-neighbour sites, ageing concentrates at CpG, different channels.)*
5. Name one way a mutational signature or mutation burden changes treatment. *(A mismatch-repair / high-TMB signature flags immunotherapy sensitivity; an HR-deficiency signature flags PARP-inhibitor sensitivity.)*
:::

:::exercise
How many signatures are there, really? In practice you do not know the number of processes in advance, you must choose the number of NMF components. (a) Run NMF for k = 1, 2, 3, 4, 5 components on the catalogue matrix and record the reconstruction error each time. (b) Plot error versus k and find the "elbow". (c) Does the elbow fall at the true number (3)? (d) Explain why choosing k too large is dangerous here (hint: what happens when you ask for more signatures than really exist?), and relate it to overfitting from chapter 8.
:::

<details><summary>Solution sketch</summary>

```python
errs = []
for k in range(1, 6):
    m = NMF(n_components=k, init="nndsvda", max_iter=3000, random_state=0).fit(V)
    errs.append(m.reconstruction_err_)
for k, e in zip(range(1, 6), errs):
    print(f"k={k}: reconstruction error {e:.0f}")
```

The reconstruction error drops steeply from k = 1 to k = 3, then flattens: an elbow at 3, the true number of processes. Adding a fourth or fifth component barely improves the fit because there is no fourth real process to capture, so the extra components start fitting *noise*, splitting a real signature into two look-alikes or inventing a spurious flat one. That is overfitting in exactly the chapter 8 sense: more parameters always fit the training catalogue better, but the extra "signatures" do not generalise and are not real biology. In practice people choose k by this elbow plus a stability criterion (real signatures reappear across many random restarts; spurious ones do not), which is how the field avoids over-reporting mutational processes.

</details>
