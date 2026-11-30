"""Matrica konfuzije, čistoća, entropija i opis pronađenih ko-klastera."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .algoritam import multipartition


def matrica_konfuzije(klase, klasteri, imena_klasa):
    """Retci su pronađeni klasteri dokumenata, stupci stvarne klase."""
    
    k = max(len(imena_klasa), klasteri.max() + 1)
    return np.column_stack([np.bincount(klasteri[klase == ime], minlength=k) for ime in imena_klasa])


def cistoca(C):
    return C.max(axis=1).sum() / C.sum()


def entropija(C):
    P = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(P > 0, P * np.log(P), 0).sum(axis=1) / np.log(C.shape[1])

    return (C.sum(axis=1) / C.sum()) @ H


def poravnaj(rez_k, klase, imena_klasa):
    """Preimenuje klastere tako da D_l što bolje odgovara l-toj klasi (samo radi preglednosti)."""

    C = matrica_konfuzije(klase, rez_k.dokumenti, imena_klasa)
    retci, stupci = linear_sum_assignment(-C)
    poredak = list(retci[np.argsort(stupci)]) + [r for r in range(len(C)) if r not in retci]
    nova = np.empty(len(C), dtype=int)
    nova[poredak] = np.arange(len(C))

    return rez_k._replace(rijeci=nova[rez_k.rijeci], dokumenti=nova[rez_k.dokumenti])


def top_rijeci(A, rjecnik, rez_k, k, broj=7):
    """Riječi klastera W_l s najvećom ukupnom težinom bridova prema dokumentima vlastitog klastera D_l."""
    redovi = []

    for l in range(k):
        r = np.where(rez_k.rijeci == l)[0]
        unutarnje = np.asarray(A[r][:, rez_k.dokumenti == l].sum(axis=1)).ravel()
        redovi.append(" ".join(rjecnik[r[np.argsort(-unutarnje)[:broj]]]))

    return redovi


def prikazi(naslov, A, klase, rjecnik, k, imena_klasa, l=None):
    """Pokreće Multipartition i ispisuje matricu konfuzije, top riječi i mjere kvalitete."""

    rez_k = poravnaj(multipartition(A, k, l=l), klase, imena_klasa)
    C = matrica_konfuzije(klase, rez_k.dokumenti, imena_klasa)

    print(f"{naslov}:  ℓ = {len(rez_k.sigma) - 1},  σ = {rez_k.sigma}")
    print(pd.DataFrame(C, index=[f"D{j}" for j in range(len(C))], columns=imena_klasa))

    for j, rijeci in enumerate(top_rijeci(A, rjecnik, rez_k, k)):
        print(f"  W{j}: {rijeci}")

    print(f"  čistoća = {cistoca(C):.4f}   entropija = {entropija(C):.4f}")
    return rez_k


def po_broju_vektora(A, klase, k, imena_klasa, raspon_l=range(1, 9)):
    """Čistoća i entropija za Multipartition(k) sa svakim ℓ iz raspon_l; indeks tablice je ℓ."""

    redovi = []
    for l in raspon_l:
        C = matrica_konfuzije(klase, multipartition(A, k, l=l).dokumenti, imena_klasa)
        redovi.append({"ℓ": l, "čistoća": cistoca(C), "entropija": entropija(C)})

    return pd.DataFrame(redovi).set_index("ℓ")
