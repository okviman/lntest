# LN's $t$-test

[![CI](https://github.com/okviman/lntest/actions/workflows/ci.yml/badge.svg)](https://github.com/okviman/lntest/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ln-ttest.svg)](https://pypi.org/project/ln-ttest/)

Differential expression testing with LN's $t$-test, on an asymptotically unbiased estimator of the log-fold change.

## Installation

```bash
pip install ln-ttest
```

## Usage

```python
from lntest import rank_genes_groups_ln

rank_genes_groups_ln(adata, groupby="leiden", layer="norm_counts")  # counts or normalized values, not log-transformed
adata.uns["rank_genes_groups"]["logfoldchanges"]
adata.uns["rank_genes_groups"]["lfc_se"]
```

`rank_genes_groups_ln` takes the main arguments of
[`scanpy.tl.rank_genes_groups`](https://scanpy.readthedocs.io/en/stable/api/generated/scanpy.tl.rank_genes_groups.html)
and stores its results in the same place.
`lfc_se` holds the standard error of each log-fold change.

To select the markers of each cluster, we recommend taking the genes that LN's $t$-test calls significant and up in the
cluster, ranked by the log ratio of their detection rates over its standard error:

```python
rank_genes_groups_ln(adata, groupby="leiden", layer="norm_counts", corr_method="bonferroni", rankby="markers")
adata.uns["rank_genes_groups"]["names"]["3"][:20]  # the top 20 markers of cluster 3
```

For two groups of cells, `get_LN_lfcs(Y, X)` returns the log-fold change of `Y` over `X` and the p-value of each gene.

## API

`lntest` exports [`rank_genes_groups_ln`](#lntestrank_genes_groups_ln), [`get_LN_lfcs`](#lntestget_ln_lfcs),
[`get_LN_lfcs_sparse`](#lntestget_ln_lfcs_sparse), [`trigamma_diff`](#lntesttrigamma_diff) and
[`CORR_METHODS`](#lntestcorr_methods).

### `lntest.rank_genes_groups_ln`

```python
rank_genes_groups_ln(adata, groupby, groups=None, reference="rest", n_genes=None, use_raw=None, layer=None,
                     key_added="rank_genes_groups", test="t", rankby_abs=False, sparse=True,
                     corr_method="benjamini-hochberg", rankby="score")
```

Ranks the genes of each group by LN's $t$-test, as `scanpy.tl.rank_genes_groups` does.

| Parameter | Default | Description |
|---|---|---|
| `adata` | required | AnnData of counts or normalized values, not log-transformed. Each cell is scaled to 10,000 before the test. |
| `groupby` | required | The column of `adata.obs` that holds the groups. |
| `groups` | `None` | The groups to test, or `None` or `"all"` for every group. |
| `reference` | `"rest"` | `"rest"` to test each group against all other cells, or the group to test each group against. |
| `n_genes` | `None` | The number of genes stored per group, or `None` for all of them. |
| `use_raw` | `None` | Whether to test `adata.raw`. `None` means `True` when `adata.raw` exists and `layer` is not given. |
| `layer` | `None` | The layer to test, in place of `adata.X`. |
| `key_added` | `"rank_genes_groups"` | The key of `adata.uns` the results are stored under. |
| `test` | `"t"` | `"t"` for the $t$-test with Welch's degrees of freedom, any other value for a $z$-test. |
| `rankby_abs` | `False` | Whether to rank the genes by the absolute value of the statistic. |
| `sparse` | `True` | Whether to pass the matrix of each group on as sparse. Both values give the same results. |
| `corr_method` | `"benjamini-hochberg"` | Multiple-testing correction, one of [`CORR_METHODS`](#lntestcorr_methods), computed as scanpy computes it. |
| `rankby` | `"score"` | `"score"` orders the genes of each group by the test statistic, as scanpy does. `"markers"` puts the markers of the group first, i.e. the genes with an adjusted p-value below 0.05 and a positive statistic, ranked by the marker score. The other genes follow in the `"score"` order. |

Returns `None`. `adata.uns[key_added]` holds scanpy's `names`, `scores` (the test statistic), `logfoldchanges`, `pvals`
and `pvals_adj`, as well as `lfc_se`, the standard error of each log-fold change. With `rankby="markers"` it also holds
`marker_scores`, the log ratio of the detection rates of the group and of the reference over its standard error.

### `lntest.get_LN_lfcs`

```python
get_LN_lfcs(Y_, X_, normalize=True, test="t", normalization="CP10K", return_standard_error=False,
            return_statistic=False, return_log_abs_statistic=False)
```

The same test as [`get_LN_lfcs_sparse`](#lntestget_ln_lfcs_sparse), with the same parameters except `eps`, which keeps
its default, and the same return values.

### `lntest.get_LN_lfcs_sparse`

```python
get_LN_lfcs_sparse(Y_, X_, normalize=True, test="t", normalization="CP10K", return_standard_error=False,
                   return_statistic=False, return_log_abs_statistic=False, eps=1e-12)
```

LN's $t$-test of every gene, between the cells of `Y_` and the cells of `X_`.

| Parameter | Default | Description |
|---|---|---|
| `Y_`, `X_` | required | Counts of the two groups, cells × genes, dense or SciPy sparse, with the same genes in the same order. Zero and negative values count as not detected. |
| `normalize` | `True` | Whether to normalize each cell first, by `normalization`. |
| `test` | `"t"` | `"t"` for the $t$-test with Welch's degrees of freedom, any other value for a $z$-test. |
| `normalization` | `"CP10K"` | `"CP10K"` (counts per 10,000) or `"median-of-ratios"` (the size factors of DESeq2, over the non-zero values). |
| `return_standard_error` | `False` | Also return the standard error of each log-fold change. |
| `return_statistic` | `False` | Also return the test statistic. |
| `return_log_abs_statistic` | `False` | Also return the test statistic and the log of its absolute value, which stays finite where the statistic overflows. |
| `eps` | `1e-12` | Floor on the mean of the positive values before its log is taken. |

At most one of the `return_*` flags can be set.

Returns `(lfc, p_vals)`, the log2-fold change of `Y_` over `X_` and the two-sided p-values, not corrected for multiple
testing. The flags append the standard error, the statistic, or the statistic and the log of its absolute value.
A group in which no cell detects a gene counts as one cell with value 1. A gene that neither group detects has
log-fold change 0, statistic 0 and p-value 1.

### `lntest.trigamma_diff`

```python
trigamma_diff(a, n)
```

Returns `1/a - 1/n`, the difference $\psi_1(a) - \psi_1(n)$ with $\psi_1(z) = 1/z$, as the paper defines it. This is
the variance of the log detection rate, and not an approximation to the trigamma function.

| Parameter | Default | Description |
|---|---|---|
| `a` | required | The number of cells that detect each gene, as an array. `a = 0` gives `inf`. |
| `n` | required | The number of cells. |

### `lntest.CORR_METHODS`

`("benjamini-hochberg", "bonferroni")`, the values that `corr_method` accepts.

## Reproducing the paper

[`reproducibility/`](reproducibility/README.md) holds the code behind the analyses and figures of the paper, with a
table from each figure to the script that builds it.

## Example

The notebook [PBMC3k](notebooks/pbmc3k.ipynb) compares the genes that LN's $t$-test and scanpy's $t$-test call
significant on the 3k PBMC data set from 10x Genomics.
