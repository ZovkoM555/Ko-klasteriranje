# Implementation

This project implements and tests the co-clustering method from

> I. S. Dhillon. *Co-clustering documents and words using bipartite spectral graph partitioning.* KDD 2001, pp. 269–274.

The code started out in two Jupyter notebooks (`ko_klasteriranje_Dhillon2001.ipynb` and `primjer_10_dokumenata.ipynb`). It is now a
small Python package, `kokluster`, plus three scripts that reproduce the notebooks. The notebooks are still in the repository and
contain the full written explanation (in Croatian); this document describes the code.

Identifiers and console output are in Croatian, as in the notebooks. Where a name is not obvious, its English meaning is given in
parentheses.

---

## 1. Layout

```
kokluster/                  reusable package
    __init__.py             re-exports the main algorithm API
    algoritam.py            normalisation, SVD, Bipartition / Multipartition      (algoritam = algorithm)
    graf.py                 bipartite graph, cuts, Laplacian, induced clusters     (graf = graph)
    evaluacija.py           confusion matrix, purity, entropy, top words          (evaluacija = evaluation)
    podaci.py               small example, Yahoo_K5 and BBC loaders               (podaci = data)
    crtanje.py              shared plotting helpers                               (crtanje = drawing)
    stil.py                 colours, matplotlib style, figure saving              (stil = style)

teorija.py                  main notebook, sections 2–9: theory checked on a 12 × 9 example   (teorija = theory)
eksperimenti.py             main notebook, section 10: Yahoo_K5 and BBC News experiments       (eksperimenti = experiments)
primjer_10_dokumenata.py    second notebook: the algorithm step by step on 10 invented documents

data/                       datasets (downloaded on first use if missing)
slike/                      figures written by the scripts (created on first run)              (slike = images)
requirements.txt            numpy, scipy, pandas, matplotlib, scikit-learn
```

Dependencies between modules go one way: `algoritam` depends only on numpy/scipy/scikit-learn; `evaluacija` uses `algoritam`;
`crtanje` uses `stil`. `graf` and `podaci` are independent. The scripts import from the package and contain no reusable logic
apart from script-specific plots.

---

## 2. Conventions

- **Matrix orientation.** The term–document matrix `A` is always **words × documents** (`m × n`), as in the paper. Rows are
  words, columns are documents. Loaders transpose where the source format differs (scikit-learn's `CountVectorizer` returns
  documents × words).
- **Vertex order.** Wherever words and documents are stacked (adjacency matrix `M`, point matrix `Z`, label vectors), the `m` words
  come first and the `n` documents after them.
- **Labels.** Cluster labels are integers `0 … k-1`. They are arbitrary; scripts relabel them only for readability (see
  `poravnaj` and the relabelling in `primjer_10_dokumenata.py`).
- **Dense vs sparse.** Functions in `graf.py` work on dense numpy arrays and are meant for small graphs. Functions in
  `algoritam.py` accept dense or sparse input and work internally with `scipy.sparse` CSR matrices.

---

## 3. From the paper to the code

| Paper | Meaning | Code |
|---|---|---|
| eq. (1), (2) | cut between vertex sets | `graf.rez(M, oznake)` (`rez` = cut) |
| `M = [[0, A], [Aᵀ, 0]]` | adjacency matrix of the bipartite graph | `graf.matrica_susjedstva(A)` |
| Def. 1, eq. (3) | Laplacian `L = D − M` | `graf.laplaceova(M)` |
| Theorem 1 | incidence matrix `I_G`, `L = I_G I_Gᵀ` | `graf.matrica_incidencije(M)` |
| Theorem 1.5 | number of zero eigenvalues = number of components | `graf.broj_nula(L)` |
| eq. (7) | ratio cut / normalised cut objective `Q` | `graf.Q(M, oznake, tezine)` (`tezine` = vertex weights) |
| Lemma 1 | generalised partition vector `q` | `graf.generalizirani_vektor(oznake, tezine)` |
| Section 3 | word clusters induced by document clusters and vice versa | `graf.inducirani_klasteri_rijeci`, `graf.inducirani_klasteri_dokumenata`, `graf.naizmjenicno` |
| `A_n = D₁^{-1/2} A D₂^{-1/2}` | normalised matrix | `algoritam.normaliziraj(A)` |
| eq. (10) | leading singular triples of `A_n` | `algoritam.vodece_singularne(An, r)` |
| eq. (11), (12) | scaled point matrix `Z` | built inside `algoritam.multipartition` |
| Bipartition / Multipartition(k) | the algorithms | `algoritam.bipartition`, `algoritam.multipartition` |

The theory itself (Theorems 1–4, the SVD connection) is not a separate module: `teorija.py` checks each statement numerically on the
small example with the functions above.

---

## 4. The algorithm (`kokluster/algoritam.py`)

### `normaliziraj(A) -> (An, d1, d2)`  (*normalise*)

1. Converts `A` to a float CSR matrix.
2. Computes `d1` (row sums, word degrees) and `d2` (column sums, document degrees).
3. Raises `ValueError` if any row or column is empty, because `D₁` and `D₂` must be invertible. Callers must remove empty words
   and documents first (the BBC loader does this).
4. Returns `An = diag(d1^{-1/2}) · A · diag(d2^{-1/2})` as CSR, together with `d1` and `d2`.

### `vodece_singularne(An, r) -> (U, s, V)`  (*leading singular*)

Returns the `r` largest singular triples, sorted in **descending** order of σ.

- If `min(An.shape) <= 300`, it uses the dense `np.linalg.svd` and keeps the first `r` triples.
- Otherwise it uses Lanczos (`scipy.sparse.linalg.svds`, `random_state=0`). `svds` returns singular values in **ascending**
  order, so the result is re-sorted. Without the re-sort the wrong pair would be dropped as "trivial".
- **Sign convention.** A singular pair `(u, v)` is only defined up to a joint sign. For reproducible figures, each pair is flipped
  so that the entry of `v` with the largest absolute value is positive. The same sign is applied to `u`, so `A_n v = σ u` still
  holds.

### `multipartition(A, k, l=None, random_state=0) -> Kokluster`

1. `l` defaults to `⌈log₂ k⌉`, the paper's rule. Pass `l` explicitly to override it (section 10.3 shows why that can help).
2. `An, d1, d2 = normaliziraj(A)`.
3. `U, s, V = vodece_singularne(An, l + 1)`. The first triple (σ₁ = 1, `u₁ ∝ √d1`, `v₁ ∝ √d2`) is trivial and is dropped.
4. Builds the points of eq. (12):
   ```
   Z = [ U[:, 1:] / √d1 ]     m rows, one per word
       [ V[:, 1:] / √d2 ]     n rows, one per document
   ```
   so `Z` has shape `(m + n, l)`.
5. Runs `sklearn.cluster.KMeans(n_clusters=k, n_init=10, random_state=random_state)` on **all** rows of `Z` at once. Words and
   documents live in the same space, so every cluster contains both.
6. Returns a `Kokluster` namedtuple:

   | field | contents |
   |---|---|
   | `rijeci` | labels of the `m` words (`rijeci` = words) |
   | `dokumenti` | labels of the `n` documents |
   | `Z` | the `(m + n) × l` point matrix |
   | `sigma` | the `l + 1` leading singular values of `A_n`, including σ₁ = 1 |

   `len(sigma) - 1` is therefore the `ℓ` actually used.

### `bipartition(A, random_state=0)`

`multipartition(A, 2)`. With `k = 2`, `ℓ = 1`, so `Z[:, 0]` is the vector `z₂` of eq. (11) and k-means runs on one-dimensional
data, as in the paper's *Bipartition* algorithm.

### Using it on your own data

```python
import scipy.sparse as sp
from kokluster import multipartition

A = sp.csr_matrix(...)               # words × documents, no empty rows or columns
rez = multipartition(A, k=4)         # or multipartition(A, k=4, l=3)
rez.rijeci, rez.dokumenti            # cluster label per word / per document
```

---

## 5. Graph utilities (`kokluster/graf.py`)

All functions take dense arrays and are written for clarity on small graphs.

- `matrica_susjedstva(A)` builds the `(m+n) × (m+n)` block matrix `[[0, A], [Aᵀ, 0]]`.
- `rez(M, oznake)` sums `M[i, j]` over all pairs with different labels and divides by 2, because each edge appears twice in the
  symmetric `M`. It works for any number of parts (eq. (2)).
- `laplaceova(M)` returns `diag(row sums) − M`.
- `matrica_incidencije(M)` takes each edge `{i, j}` once from the upper triangle and gives it a column with `+√E_ij` at row `i`
  and `−√E_ij` at row `j`.
- `broj_nula(L, tol=1e-10)` counts eigenvalues of `L` with absolute value below `tol`.
- `Q(M, oznake, tezine)` computes `cut/weight(V₁) + cut/weight(V₂)` for a 0/1 labelling. With `tezine = 1` this is the ratio cut;
  with `tezine` = vertex degrees it is the normalised cut.
- `generalizirani_vektor(oznake, tezine)` returns `q` from Lemma 1: `+√(η₂/η₁)` on `V₁`, `−√(η₁/η₂)` on `V₂`.
- `inducirani_klasteri_rijeci(A, oznake_dok, k)` assigns each word to the document cluster with the largest total edge weight
  (`argmax`). `inducirani_klasteri_dokumenata` does the reverse.
- `naizmjenicno(A, oznake_dok, k, max_iter=20)` (*alternately*) alternates the two until the document labels stop changing.
  It demonstrates why the paper needs a balanced, global criterion: from random starts it usually collapses to one cluster.
- `sve_bipartcije_ncut(M, blok=2**16)` (*all bipartitions*) enumerates every non-trivial bipartition and returns the
  normalised cut of each together with its bit mask. Bit `i` of the mask is 1 when vertex `i` is in `V₁`. The last vertex is
  always in `V₂`, so each bipartition is counted once: `2^(n−1) − 1` of them (1 048 575 for the 21-vertex example). Masks are
  processed in blocks of `blok` rows to bound memory; cut and volume for a whole block are computed with two matrix products.
  This is exponential and only practical for about 25 vertices or fewer.
- `kosinus(a, b)` returns `|cos ∠(a, b)|`, used to compare vectors that are equal up to scale or sign.
- `opis(oznake, imena, k)` formats a partition as `{…} | {…}` for printing (`opis` = description).

---

## 6. Evaluation (`kokluster/evaluacija.py`)

- `matrica_konfuzije(klase, klasteri, imena_klasa)` (*confusion matrix*): rows are found document clusters, columns are true
  classes in the order of `imena_klasa`. The number of rows is `max(number of classes, number of clusters)`, so the matrix is
  square or taller.
- `cistoca(C)` (*purity*): `Σ_l max_i C[l, i] / n`.
- `entropija(C)` (*entropy*): the size-weighted average of each cluster's class entropy, normalised by `log c` (c = number of
  classes) so it lies in [0, 1]. Empty clusters contribute 0.
- NMI comes from `sklearn.metrics.normalized_mutual_info_score`. It is reported because purity is misleading on Yahoo_K5,
  where one class covers almost 60 % of the documents.
- `poravnaj(rez_k, klase, imena_klasa)` (*align*) relabels clusters so that cluster `l` matches class `l` as well as possible,
  using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment` on `−C`). Clusters left unmatched (when there are more
  clusters than classes) get the remaining labels. Both word and document labels are remapped. This changes only the
  presentation, not the clustering.
- `top_rijeci(A, rjecnik, rez_k, k, broj=7)` (*top words*): for each cluster `l`, ranks the words of `W_l` by total edge weight to
  the documents of `D_l` and returns the first `broj` as a string. This is how the paper chooses the words in its tables.
- `prikazi(naslov, A, klase, rjecnik, k, imena_klasa, l=None)` (*show*) runs `multipartition`, aligns the labels and prints the
  singular values, confusion matrix, top words, purity, entropy and NMI. It returns the aligned `Kokluster`.

---

## 7. Data (`kokluster/podaci.py`)

All paths are resolved relative to the project root (`data/` next to the `kokluster` folder), so the scripts work from any
current directory.

### Small example: `mali_primjer() -> (A, words, documents)`

The nine titles from Deerwester et al. (1990): five on human–computer interaction (`c1`–`c5`) and four on graph theory
(`m1`–`m4`), with the 12 words that appear in at least two titles. `A[i, j]` counts occurrences of word `i` in title `j` after
lower-casing and splitting on non-letters (`tokeni`, *tokens*).

### Yahoo_K5: `ucitaj_yahoo() -> (A, klase, rjecnik)`  (*load Yahoo*)

- 2340 Reuters articles from Yahoo (October 1997), six categories, 1458 stemmed words (Boley's K5 matrix, the one the paper uses).
- If missing, three files are downloaded from the Internet Archive into `data/yahoo_k5/` (URLs in `IZVORI_YAHOO`):
  - `matrix.sparse`: lines `document word count`, 1-based. It is read into a CSR matrix with rows = words, columns = documents.
  - `words.list`: the vocabulary, one word per line, in row order.
  - `doc.labeled`: lines `index label URL`. The class is the first letter of the label (`B, E, H, P, S, T`), mapped through
    `RUBRIKE_YAHOO`. Entertainment has sub-labels such as `Ef`; they all count as Entertainment.
- The resulting matrix matches the paper's Table 1 exactly (2340 documents, 1458 words, 237 969 non-zeros). The labels give 1389
  Entertainment articles where the paper says 1384; the paper's per-class counts sum to 2335 instead of 2340, so the paper most
  likely has a typo.

### BBC News: `ucitaj_bbc(min_df=0.002, max_df=0.15) -> (A, klase, rjecnik)`

- 2225 BBC articles (2004–2005) in five categories, from Kaggle (`yufengdev/bbc-fulltext-and-category`, CC0). If missing, the zip
  is downloaded through Kaggle's public API URL and `bbc-text.csv` is extracted into `data/bbc/`.
- Preprocessing, chosen to follow the paper:
  1. drop the 99 duplicate texts (2126 articles remain);
  2. `CountVectorizer(stop_words="english", min_df=0.002, max_df=0.15)`: removes English stop words and words in fewer than
     0.2 % or more than 15 % of documents. Edge weights are raw term frequencies; there is no stemming;
  3. drop documents that end up with no words, then transpose to words × documents.
- Result: 8803 words × 2126 documents, 247 940 non-zeros.

### `preuzmi(url, cilj, pokusaja=3)`  (*download*)

Downloads with `urllib`, a 120 s timeout and up to three attempts, 5 s apart. After the last failure it raises `RuntimeError`
with the URL.

---

## 8. Plotting (`kokluster/stil.py`, `kokluster/crtanje.py`)

- `stil.postavi_stil(prikazi=False)` (*set style*) sets the shared matplotlib style: colour cycle `BOJE`, light background, muted
  grid and axes. `PLAVA` is a sequential blue colormap used for matrices.
- `stil.spremi(fig, ime)` (*save*) writes `slike/<ime>.png`, prints the path and closes the figure. If the script was started with
  `--prikazi`, it also calls `plt.show()` first.
- `crtanje.nacrtaj_bipartitni(...)` draws a bipartite graph: words as circles on the left, documents as squares on the right,
  edge width proportional to weight, colours by cluster if labels are given.
- `crtanje.legenda(ax, k)` adds a legend with one colour per cluster and the circle/square shape key.
- `crtanje.gustoca(B, binova=110)` (*density*) splits a large sparse matrix into `binova × binova` blocks and returns the share of
  non-zeros in each. It is used to draw the reordered Yahoo and BBC matrices, which are too large to show element by element.

---

## 9. Scripts

Each script has a `main()` that runs the notebook cells in their original order, with section headings printed between them.
Tables that the notebooks showed with `display()` or as coloured pandas Stylers are printed as plain text. Matrices are
printed with zeros as blank cells, without the colour shading. Every script calls `sys.stdout.reconfigure(encoding="utf-8")`
so that Croatian letters and maths symbols print correctly in a Windows console.

```
pip install -r requirements.txt
python teorija.py                  # add --prikazi to also open the figures
python eksperimenti.py
python primjer_10_dokumenata.py
```

### `teorija.py` (sections 2–9)

| Section | What runs | Figures |
|---|---|---|
| 2 | builds `A` and `M` for the small example | `02_bipartitni_graf.png` |
| 3 | `naizmjenicno` from the true topics and from 5 random starts | |
| 4 | checks all seven properties of Theorem 1; removes the bridge word *survey* to show two zero eigenvalues | |
| 5 | Theorem 2 on a random bipartition | |
| 6 | Lemma 1 and Theorem 3 for ratio and normalised cut; `N = 2 − S`; solves `L z = λ D z` with `scipy.linalg.eigh(L, D)` | |
| 7 | compares the spectrum of the generalised problem with `1 ± σ` from the SVD of `A_n`; compares `z₂` from both | |
| 9 | `bipartition` on the small example; brute force over all 1 048 575 bipartitions; Shi–Malik best threshold on `z₂` | `09_bipartition.png`, `09_egzaktni_optimum.png` |

**Reproducibility.** One generator, `rng = np.random.default_rng(0)`, is shared by sections 3, 4 and 5, exactly as in the
notebook. Changing the order of those sections or adding draws from `rng` changes the random starts, `x` and the random
bipartition, and so the printed numbers.

### `eksperimenti.py` (section 10)

- `yahoo()` loads Yahoo_K5, compares its size with the paper, runs `prikazi` with `k = 6` (ℓ = 3) and prints the paper's Table 7
  (stored as `TABLICA7`, `RIJECI7`) for comparison.
- `bbc()` loads BBC News and runs `prikazi` with `k = 5` twice: with the paper's ℓ = 3 and with ℓ = 4.
- `slika_blokova(...)` (*block figure*) reorders rows and columns of both matrices by cluster and draws their block density →
  `10_blok_struktura.png`.
- `broj_vektora(...)` (*number of vectors*) runs `multipartition` for ℓ = 1 … 8 on both datasets, prints purity and NMI for each
  and plots them → `10_broj_vektora.png`.

### `primjer_10_dokumenata.py` (second notebook)

A teaching example that spells the algorithm out with pandas instead of calling `multipartition`, so that every intermediate
value has a word or document name attached.

- **Data:** `DOKUMENTI` holds 10 invented articles (sport S1–S4, cooking K1–K3, technology T1–T3) as word-count dicts; `RIJECI`
  fixes the order of the 50 words. S4 deliberately mixes sport and technology, and eight general words appear across topics.
- **Steps 1–8:** build `A`, degrees, `A_n`, dense SVD, coordinates with ℓ = 2, then `KMeans(3, n_init=10, random_state=0)` on the
  60 points. This is the same computation as `multipartition(A, 3)`, with two presentation differences: the singular-vector
  signs are chosen so that S1 has positive coordinates, and clusters are numbered in the order in which documents S1, S2, …, T3
  first reach them.
- **Appendix R1–R6:** recomputes the SVD from the eigen-decomposition of the 10 × 10 matrix `B = A_nᵀ A_n` and checks that it
  agrees with step 6. It then runs the first k-means iteration by hand (initial centres drawn with `default_rng(0)`), and runs
  `k_sredine_rucno` (Lloyd's algorithm, *manual k-means*) to convergence from that start and from a worse one
  (`default_rng(1)`) that ends in a local minimum.
- Figures: `p10_03_bipartitni_graf.png`, `p10_06_tocke.png`, `p10_07_k_sredine.png`, `p10_08_blokovi.png`,
  `p10_r6_prva_iteracija.png`.

---

## 10. Verification

All three scripts were run with Python 3.12, numpy 2.5, scikit-learn 1.9, and their printed output was compared with the outputs
saved in the notebooks. Every number matched. Key results:

| Run | Result |
|---|---|
| Small example, Bipartition | normalised cut 0.0832, second best of 1 048 575; exact optimum 0.0783 (found by the Shi–Malik threshold); lower bound λ₂ = 0.0305 |
| Yahoo_K5, k = 6, ℓ = 3 | purity 0.8440, entropy 0.2406, NMI 0.5813 (paper's Table 7: purity 0.8205, entropy 0.2431) |
| BBC News, k = 5, ℓ = 3 | purity 0.7164, NMI 0.6482 (business and politics merged) |
| BBC News, k = 5, ℓ = 4 | purity 0.8500, entropy 0.2959, NMI 0.7106 (all five categories found) |
| 10-document example | three topics recovered; S4 joins technology; 132 of 145 edge weights inside the blocks (91 %) |

---

## 11. Limitations and notes

- **Choice of ℓ.** `⌈log₂ k⌉` is the paper's rule and the default, but it is not always enough: on BBC News ℓ = 4 is clearly
  better than ℓ = 3, and larger ℓ makes it worse again. On Yahoo_K5 NMI mostly rises with ℓ. Treat ℓ as a parameter to check on
  the data.
- **Hard assignments.** Every word belongs to exactly one cluster. General words that occur across topics end up in whichever
  cluster centre is nearest, often the most central one.
- **k-means initialisation.** Results depend on k-means starts; `n_init=10` with a fixed `random_state` makes them reproducible.
  Different scikit-learn versions could in principle give slightly different clusters.
- **Dense/sparse switch.** The 300 threshold in `vodece_singularne` is a practical cut-off, not a tuned value. Both paths give the
  same triples up to sign, and the sign is then fixed.
- **Small-graph helpers.** `graf.py` builds dense `(m+n) × (m+n)` matrices and `sve_bipartcije_ncut` is exponential. They exist
  to check the theory, not for real datasets.
- **Network access.** The first run of `eksperimenti.py` needs internet access if `data/` is empty. The Yahoo files come from the
  Internet Archive, because Boley's original page is offline.
