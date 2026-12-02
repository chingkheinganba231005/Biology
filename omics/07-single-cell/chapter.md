---
title: Single-cell RNA-seq
label: Omics and ML · Chapter 7
number: "7"
subtitle: Bulk RNA-seq averages over millions of cells; single-cell RNA-seq reads each one. We run the real analysis with Scanpy, the standard single-cell toolkit, quality control, normalisation, highly variable genes, PCA, a neighbour graph, Leiden clustering, UMAP and marker-gene annotation, on 2,700 real human blood cells.
notebook: single_cell.ipynb
time: About 3 hours
needs: Chapter 6 and Primer S1
prev: ../06-rnaseq/index.html
prev_title: 6 · Transcriptomics
next: ../08-ml-cancer/index.html
next_title: 8 · Machine learning for cancer genomics
---

Chapter 6 measured the *average* expression over all the cells in a sample. But a tumour, a blood sample or a piece of brain is a mixture of many cell types, and the average hides the interesting parts: a signal that doubles in a rare cell type is invisible in the bulk. **Single-cell RNA-seq** (scRNA-seq) measures the transcriptome of each cell on its own, thousands or millions at a time. It has redrawn the map of biology and is probably the most important experimental advance of the last decade. This chapter runs the whole standard pipeline, from raw counts to labelled cell types, on a classic real dataset of 2,700 human immune cells.

:::eli5
Bulk RNA-seq is like blending a fruit salad and asking "how much apple is in here?", you get an average and lose the pieces. Single-cell RNA-seq keeps every piece separate and reads each one, so you discover the salad contains apple, orange and grape, and how many of each. The computer's job is to take thousands of these individual readings, sort the cells into groups by which genes they use, and name each group from known marker genes.
:::

:::prereq
<ul>
<li><b>Chapter 6</b>: counts, library-size normalisation and the idea of expression. Single cells are the same idea, one cell at a time.</li>
<li><b>Primer S1</b>: why counts are noisy, and why single cells are extra sparse (few molecules per cell).</li>
<li><b>Maths</b>: a cell is a point in gene space (a vector); clustering groups nearby points; PCA rotates to the directions with the most spread. We explain each as it comes up.</li>
<li><b>Biology</b>: P1 (cells), P10 (immune cells) for the blood cell types we'll name.</li>
</ul>
:::

:::tools
<b>What the industry uses, and what we use here.</b> <b>Scanpy</b> (Python) is the standard single-cell toolkit; <b>Seurat</b> (R) is its equivalent in the other half of the field. Both store data in an annotated matrix object (<code>AnnData</code> in Python) and run the same pipeline. We use real Scanpy throughout, so the exact functions you run in this chapter (<code>sc.pp.normalize_total</code>, <code>sc.pp.highly_variable_genes</code>, <code>sc.pp.neighbors</code>, <code>sc.tl.leiden</code>, <code>sc.tl.umap</code>, <code>sc.tl.rank_genes_groups</code>) are the ones used in published papers and in industry. If "scRNA-seq / Scanpy / Seurat" is on a job description, this chapter is the hands-on version of it.
:::

## The data, and the AnnData object

We use the famous **PBMC3k** dataset from 10x Genomics: peripheral blood mononuclear cells (the immune cells in blood, prerequisite P10) from one healthy donor. Each cell's mRNA was captured in a droplet, tagged with a cell-specific barcode, and sequenced. The result is a **cell × gene** count matrix, huge and mostly empty, because each cell yields only a few thousand mRNA molecules (**dropouts**).

Scanpy keeps everything, counts, per-cell and per-gene annotations, and later results, in one `AnnData` object. Think of it as a spreadsheet of counts (`.X`) with sticky notes attached to the rows (`.obs`, one per cell) and columns (`.var`, one per gene). Every Scanpy function reads and writes this object, which is why the pipeline reads so cleanly.

```python
import numpy as np
import pandas as pd
import scipy.io, scipy.sparse, gzip
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

mpl.rc("figure", dpi=110); mpl.rc("axes", labelsize=12, titlesize=13)
sc.settings.verbosity = 0
IMAGES = Path("images"); IMAGES.mkdir(exist_ok=True)
def save_fig(name):
    plt.tight_layout(); plt.savefig(IMAGES / f"{name}.png", dpi=150, bbox_inches="tight")
R = {}

# the 10x files are: a sparse count matrix (genes x cells), a gene list, and cell barcodes.
# build an AnnData with cells as rows and genes as columns (Scanpy's convention).
M = scipy.io.mmread(gzip.open("datasets/matrix.mtx.gz", "rb")).T.tocsr()        # cells x genes
symbols = [l.split("\t")[1].strip() for l in open("datasets/genes.tsv")]        # gene symbols
barcodes = [l.strip() for l in open("datasets/barcodes.tsv")]
adata = ad.AnnData(X=M, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=symbols))
adata.var_names_make_unique()                                                   # some symbols repeat

sparsity = 100 * (1 - adata.X.nnz / (adata.n_obs * adata.n_vars))
print(adata)
print(f"\nsparsity: {sparsity:.0f}% of the matrix is zero")
R["n_cells"] = f"{adata.n_obs:,}"; R["n_genes_tot"] = f"{adata.n_vars:,}"; R["sparsity"] = f"{sparsity:.0f}"
```

The matrix is {{sparsity}}% zeros. Scanpy stores it sparsely (only the non-zero entries), the first thing that's different from bulk analysis.

## Quality control: not every barcode is a good cell

Some droplets hold a dying cell, two cells stuck together, or just ambient RNA. Scanpy computes the standard quality metrics in one call, then we filter on three of them: counts per cell, genes detected per cell, and the fraction of counts from **mitochondrial** genes (a high fraction means a stressed or dying cell whose cytoplasmic RNA has leaked out, prerequisite P1).

```python
# mark mitochondrial genes, then let Scanpy compute all the QC metrics onto adata.obs
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, col, label, cut in [(axs[0], "n_genes_by_counts", "genes per cell", (200, 2500)),
                            (axs[1], "total_counts", "counts per cell", None),
                            (axs[2], "pct_counts_mt", "% mitochondrial", (None, 5))]:
    ax.hist(adata.obs[col], bins=60, color="#5b3a8c")
    for c in (cut or []):
        if c: ax.axvline(c, color="#c2416b", ls="--")
    ax.set_xlabel(label); ax.set_ylabel("cells")
axs[1].set_yscale("log")
save_fig("qc"); plt.show()

n_before = adata.n_obs
sc.pp.filter_cells(adata, min_genes=200)                 # drop near-empty droplets
sc.pp.filter_genes(adata, min_cells=3)                   # drop genes seen in almost no cell
adata = adata[(adata.obs.n_genes_by_counts < 2500) & (adata.obs.pct_counts_mt < 5)].copy()  # doublets, dying
print(f"kept {adata.n_obs:,} of {n_before:,} cells after QC")
R["n_qc"] = f"{adata.n_obs:,}"; R["n_filtered"] = f"{n_before - adata.n_obs:,}"
```

![Figure 7-1. Quality-control distributions. Cells with too few genes (empty droplets or debris), too many (likely doublets), or high mitochondrial content (dying cells) are removed at the dashed thresholds.](images/qc.png)

We removed {{n_filtered}} low-quality cells and kept {{n_qc}}. QC is unglamorous but critical: bad cells create fake clusters and spurious biology.

## Normalisation and highly variable genes

Like bulk data (chapter 6), cells are sequenced to different depths, so we normalise each cell to the same total (10,000 counts) and take the log. Then we pick the **highly variable genes**: the ~2,000 whose expression varies most across cells carry the biological signal, while the rest are housekeeping noise that only slows things down. Scanpy does each step in one line and records what it did on the object.

```python
sc.pp.normalize_total(adata, target_sum=1e4)             # each cell -> 10,000 total counts
sc.pp.log1p(adata)                                       # log(1 + x)
adata.raw = adata                                        # stash the full log-normalised data for marker genes later

sc.pp.highly_variable_genes(adata, n_top_genes=2000)     # flags adata.var['highly_variable']
print(f"selected {int(adata.var.highly_variable.sum())} highly variable genes")

fig, ax = plt.subplots(figsize=(7, 3.8))
hv = adata.var.highly_variable.values
ax.scatter(adata.var["means"][~hv], adata.var["dispersions_norm"][~hv], s=3, alpha=0.3, color="0.7", label="all genes")
ax.scatter(adata.var["means"][hv], adata.var["dispersions_norm"][hv], s=4, alpha=0.6, color="#c2416b", label="highly variable")
ax.set_xlabel("mean expression"); ax.set_ylabel("normalised dispersion"); ax.legend(); ax.set_title("Picking the informative genes")
save_fig("hvg"); plt.show()

adata = adata[:, adata.var.highly_variable].copy()       # keep only the informative genes for what follows
```

![Figure 7-2. Each gene's normalised dispersion (how variable it is, corrected for its mean) against its mean expression. The genes above the trend (red) at each expression level carry cell-type information and are kept; the rest are dropped.](images/hvg.png)

## Dimensionality reduction: PCA

Each cell now lives in 2,000-dimensional gene space, far too many dimensions to cluster or visualise directly (the **curse of dimensionality**, chapter 8). We scale each gene to unit variance, then reduce to 50 **principal components** (PCA finds the directions of greatest variation). The top components hold the cell-type structure; the rest are mostly noise.

```python
sc.pp.scale(adata, max_value=10)                         # z-score each gene, clip extremes
sc.tl.pca(adata, n_comps=50, svd_solver="arpack")        # results land in adata.obsm['X_pca']

var_ratio = adata.uns["pca"]["variance_ratio"]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(np.arange(1, 51), 100 * var_ratio, "o-", color="#5b3a8c", ms=4)
ax.axvline(15, color="#c2416b", ls="--")
ax.set_xlabel("principal component"); ax.set_ylabel("% variance explained"); ax.set_title("Most structure is in the first ~15 components")
save_fig("pca_scree"); plt.show()
print(f"first 15 PCs capture {100 * var_ratio[:15].sum():.0f}% of the variance in the variable genes")
R["pc15"] = f"{100 * var_ratio[:15].sum():.0f}"
```

![Figure 7-3. Variance captured by each principal component. The curve flattens after about 15 components, which carry the cell-type signal; later components are mostly noise. We build the neighbour graph on the first 15.](images/pca_scree.png)

## Neighbour graph and Leiden clustering

This is the heart of modern single-cell analysis, and the real thing, not a stand-in. Scanpy builds a **k-nearest-neighbour graph** in PC space (each cell connected to its most similar cells), then finds **communities** in that graph, groups of cells more connected to each other than to the rest, with the **Leiden** algorithm. Each community is a candidate cell type. The resolution knob controls how finely it splits.

```python
sc.pp.neighbors(adata, n_neighbors=10, n_pcs=15)         # the kNN graph on the top 15 PCs
sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
n_clusters = adata.obs.leiden.nunique()
print(f"Leiden found {n_clusters} clusters")
print("cluster sizes:", dict(adata.obs.leiden.value_counts().sort_index()))
R["n_clusters"] = n_clusters
```

## Visualising with UMAP

To *see* the clusters we embed the cells in 2D with **UMAP**, a non-linear method that places similar cells near each other. This is for visualisation only, the clustering already happened in the 15-dimensional PC space, but a good map makes the structure obvious. (t-SNE is the older alternative; UMAP is the current default.)

```python
sc.tl.umap(adata)                                        # 2D coordinates in adata.obsm['X_umap']
umap = adata.obsm["X_umap"]

fig, ax = plt.subplots(figsize=(7, 6))
palette = plt.cm.tab10(np.linspace(0, 1, 10))
for i, c in enumerate(sorted(adata.obs.leiden.unique(), key=int)):
    m = (adata.obs.leiden == c).values
    ax.scatter(umap[m, 0], umap[m, 1], s=5, color=palette[i % 10], label=f"cluster {c} (n={m.sum()})")
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.legend(markerscale=2, fontsize=8)
ax.set_title("2,700 blood cells cluster into distinct types")
save_fig("umap"); plt.show()
```

![Figure 7-4. UMAP map of the cells, coloured by Leiden cluster. Each blob is a candidate cell type, found with no prior labels, purely from expression similarity.](images/umap.png)

The playground shows an embedding like this; you can colour it by cluster or by any marker gene and watch cell types light up.

::playground animations/sc_lab.html 640

## Annotation: naming the clusters

Clusters are just numbers until we identify them. Scanpy ranks each cluster's **marker genes** (genes expressed much more there than elsewhere) with a statistical test, here the Wilcoxon rank-sum test (primer S2's non-parametric test, the standard choice for this). We match the top markers to known cell-type markers (prerequisite P10). This is where biological knowledge enters.

```python
# rank marker genes for every cluster at once; uses the full gene set stashed in adata.raw
sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")

known = {
    "CD3D": "T cell", "IL7R": "CD4 T cell", "CD8A": "CD8 T cell",
    "MS4A1": "B cell", "CD79A": "B cell", "CD14": "CD14 monocyte",
    "LYZ": "monocyte", "FCGR3A": "FCGR3A monocyte", "NKG7": "NK/cytotoxic",
    "GNLY": "NK cell", "PPBP": "platelet", "FCER1A": "dendritic",
}
print("cluster : top marker genes -> likely identity")
labels = {}
for c in sorted(adata.obs.leiden.unique(), key=int):
    top = [adata.uns["rank_genes_groups"]["names"][c][i] for i in range(8)]       # top 8 markers
    hits = [known[g] for g in top if g in known]
    labels[c] = pd.Series(hits).mode()[0] if hits else "?"
    print(f"  {c} (n={int((adata.obs.leiden==c).sum()):4d}): {', '.join(top[:5])}  ->  {labels[c]}")
R["n_types"] = len(set(labels.values()))
```

Each cluster matches a known immune cell type: **T cells** (CD3D, IL7R), **B cells** (CD79A, MS4A1), **monocytes** (LYZ, CD14, FCGR3A), **NK/cytotoxic cells** (NKG7, GNLY) and a tiny cluster of **platelets** (PPBP, PF4). We've reconstructed the cellular make-up of blood from raw counts. With finer markers these split further, T cells into CD4 (IL7R) and CD8 (CD8A), monocytes into classical CD14⁺ and non-classical FCGR3A⁺, which the exercise explores. Let's confirm with a marker heatmap.

```python
marker_genes = ["CD3D", "IL7R", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A", "CD14", "LYZ", "FCGR3A", "PPBP"]
raw = adata.raw.to_adata()                                 # full log-normalised matrix (all genes)
order = sorted(adata.obs.leiden.unique(), key=lambda c: labels[c])
mat = np.array([[float(raw[(adata.obs.leiden == c).values, g].X.mean()) for g in marker_genes] for c in order])
mat = mat / (mat.max(0) + 1e-9)                            # scale each gene to its max across clusters
fig, ax = plt.subplots(figsize=(9, 4.5))
im = ax.imshow(mat, cmap="Purples", aspect="auto")
ax.set_xticks(range(len(marker_genes)), marker_genes, rotation=45, ha="right")
ax.set_yticks(range(len(order)), [f"{c}: {labels[c]}" for c in order])
plt.colorbar(im, ax=ax, label="relative expression"); ax.set_title("Marker genes identify each cluster")
save_fig("markers_heatmap"); plt.show()
```

![Figure 7-5. Mean expression of marker genes (columns) in each cluster (rows), scaled per gene. Each cluster has its own marker signature that names its cell type.](images/markers_heatmap.png)

:::idea
UMAP and t-SNE are useful but easy to over-read. The distance *between* two blobs on the map is not meaningful, only the local grouping is, and both methods can invent structure in pure noise if you over-tune them. Always confirm clusters with real marker genes, as we did, rather than trusting the picture. The number of clusters is also a choice (the Leiden resolution): too low merges cell types, too high splits noise. Biology, not the algorithm, decides the right resolution.
:::

## What single-cell analysis makes possible

This pipeline, QC → normalise → highly variable genes → PCA → neighbour graph → Leiden → UMAP → annotate, is the backbone of nearly every scRNA-seq study and exactly what you'd run at a biotech or in a lab. On top of it the field has built:

- **Cell-type atlases**: the Human Cell Atlas is cataloguing every cell type in the body; tens of millions of cells are now mapped.
- **Trajectories**: ordering cells along a developmental path (**pseudotime**), reconstructing how a stem cell becomes a neuron.
- **Tumour microenvironment**: dissecting the immune and stromal cells around a tumour, central to predicting immunotherapy response (P10, P12).
- **Spatial transcriptomics**: measuring expression while keeping each cell's physical location in the tissue.
- **Multi-omics**: measuring RNA, chromatin accessibility (P6) and protein in the same cell.

Each is an active field, and all of them start from the clustering you just built.

## Summary

| Step | Scanpy call | Why |
|---|---|---|
| Load into AnnData | `ad.AnnData` | one object holds counts + annotations |
| Quality control | `sc.pp.calculate_qc_metrics`, `filter_cells` | remove empty droplets, doublets, dying cells |
| Normalise + log | `sc.pp.normalize_total`, `log1p` | correct for per-cell depth |
| Highly variable genes | `sc.pp.highly_variable_genes` | keep the informative ~2,000 genes |
| PCA | `sc.tl.pca` | reduce to ~15 dimensions that hold the signal |
| Neighbour graph + Leiden | `sc.pp.neighbors`, `sc.tl.leiden` | group similar cells into candidate types |
| UMAP | `sc.tl.umap` | visualise the clusters in 2D |
| Marker genes | `sc.tl.rank_genes_groups` | name each cluster by known biology |

:::check
1. Why is a single-cell count matrix so sparse? *(Each cell yields few mRNA molecules, so most genes are undetected: dropouts.)*
2. Why remove cells with high mitochondrial content? *(They're likely stressed or dying, with leaked cytoplasmic RNA.)*
3. Why reduce dimensions with PCA before clustering? *(Clustering in thousands of dimensions is noisy and slow; PCA keeps the signal in ~15 dimensions.)*
4. What does Leiden actually do, and on what? *(Finds communities in the k-nearest-neighbour graph of cells built in PC space.)*
5. How is a numbered cluster turned into a named cell type? *(By its marker genes, matched to known cell-type markers.)*
:::

:::exercise
Rare cell types are the prize of single-cell analysis. (a) Re-cluster at a higher Leiden resolution (try `resolution=1.2`) to split the big blobs. (b) Find the smallest clusters and their top markers with `rank_genes_groups`. (c) Does splitting reveal a biologically real rare population (for example dendritic cells, marked by FCER1A, or platelets by PPBP), or just noise? How would you decide?
:::

<details><summary>Solution</summary>

```python
sc.tl.leiden(adata, resolution=1.2, flavor="igraph", n_iterations=2, directed=False, key_added="fine")
sc.tl.rank_genes_groups(adata, "fine", method="wilcoxon")
sizes = adata.obs.fine.value_counts()
for c in sizes.index[-4:]:                                 # the four smallest clusters
    top = [adata.uns["rank_genes_groups"]["names"][c][i] for i in range(6)]
    print(f"cluster {c} (n={sizes[c]}): {', '.join(top)}")
```

Raising the resolution splits the big T-cell and monocyte blobs into subtypes, some real (naive vs memory T cells, classical vs non-classical monocytes), some just noise. The tell-tale of a *real* rare type is a clear, specific marker signature (dendritic cells light up FCER1A and CST3; platelets light up PPBP and PF4) rather than a few scattered genes. In practice you decide by three questions: does the cluster have specific markers, is it stable when you re-run with a different seed or resolution, and does it match a known cell type? That judgement, statistics proposing and biology disposing, is the craft of single-cell analysis, and the honest handling of high-dimensional noise is the theme of chapter 8.

</details>
