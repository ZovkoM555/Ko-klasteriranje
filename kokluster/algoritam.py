"""Dhillonovi algoritmi Bipartition i Multipartition."""
from collections import namedtuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans

Kokluster = namedtuple("Kokluster", "rijeci dokumenti Z sigma")


def normaliziraj(A):
    """A_n = D1^{-1/2} A D2^{-1/2}; vraća i d1 (zbrojeve redaka) i d2 (zbrojeve stupaca)."""

    A = sp.csr_matrix(A, dtype=float)
    d1 = np.asarray(A.sum(axis=1)).ravel()
    d2 = np.asarray(A.sum(axis=0)).ravel()

    if (d1 == 0).any() or (d2 == 0).any():
        raise ValueError("D1 i D2 moraju biti regularne: uklonite prazne retke i stupce iz A.")
    
    An = sp.diags(1 / np.sqrt(d1)) @ A @ sp.diags(1 / np.sqrt(d2))
    return An.tocsr(), d1, d2


def vodece_singularne(An, r):
    """Prvih r singularnih trojki, silazno; male matrice gustim SVD-om, velike Lanczosom (svds)."""

    if min(An.shape) <= 300:
        U, s, Vt = np.linalg.svd(An.toarray(), full_matrices=False)
        U, s, V = U[:, :r], s[:r], Vt[:r].T
    else:
        U, s, Vt = svds(An, k=r, random_state=0)
        poredak = np.argsort(-s)                       # svds vraća uzlazni poredak
        U, s, V = U[:, poredak], s[poredak], Vt[poredak].T

    # predznak singularnog para je proizvoljan; fiksiramo ga radi ponovljivosti slika
    predznak = np.sign(V[np.abs(V).argmax(axis=0), np.arange(r)])
    return U * predznak, s, V * predznak


def multipartition(A, k, l=None, random_state=0):
    """Dhillonov algoritam Multipartition(k); za k = 2 to je Bipartition.

    A je matrica riječi x dokumenti. Vraća oznake klastera riječi i dokumenata,
    točke Z iz (11) (prvih m redaka su riječi) i vodeće singularne vrijednosti od A_n.
    """
    m = A.shape[0]
    l = int(np.ceil(np.log2(k))) if l is None else l
    An, d1, d2 = normaliziraj(A)
    U, s, V = vodece_singularne(An, l + 1)
    Z = np.vstack([U[:, 1:] / np.sqrt(d1)[:, None],      # (12) bez trivijalnog para (u1, v1)
                   V[:, 1:] / np.sqrt(d2)[:, None]])
    oznake = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Z)
    
    return Kokluster(oznake[:m], oznake[m:], Z, s)


def bipartition(A, random_state=0):
    return multipartition(A, 2, random_state=random_state)
