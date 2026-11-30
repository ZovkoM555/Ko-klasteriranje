"""Odjeljci 2–9 bilježnice ko_klasteriranje_Dhillon2001.ipynb: teorija rada provjerena na Deerwesterovu malom primjeru.

Pokretanje:  python teorija.py [--prikazi]
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import scipy.linalg as sla
import matplotlib.pyplot as plt

from kokluster.algoritam import bipartition
from kokluster.crtanje import legenda, nacrtaj_bipartitni
from kokluster.graf import (Q, broj_nula, generalizirani_vektor, kosinus, laplaceova, matrica_incidencije,
                            matrica_susjedstva, naizmjenicno, opis, rez, sve_bipartcije_ncut)
from kokluster.podaci import mali_primjer
from kokluster.stil import BOJE, OS, POZADINA, TINTA, TINTA2, postavi_stil, spremi


def naslov(tekst):
    print(f"\n{'=' * 100}\n{tekst}\n{'=' * 100}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prikazi", action="store_true", help="prikaži slike u prozoru")
    postavi_stil(parser.parse_args().prikazi)
    np.set_printoptions(precision=4, suppress=True, linewidth=110)
    pd.set_option("display.precision", 4)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    # ------------------------------------------------------------------------------------------------
    naslov("2. Bipartitni graf riječi i dokumenata")
    A_mali, rijeci_mali, dokumenti_mali = mali_primjer()
    m_mali, n_mali = A_mali.shape
    print(pd.DataFrame(A_mali.astype(int), index=rijeci_mali, columns=dokumenti_mali))

    M_mali = matrica_susjedstva(A_mali)
    print("\nM je simetrična:", np.allclose(M_mali, M_mali.T), "| dimenzija:", M_mali.shape,
          "| broj bridova:", int((A_mali > 0).sum()))

    fig, ax = plt.subplots(figsize=(6, 5.4))
    nacrtaj_bipartitni(A_mali, rijeci_mali, dokumenti_mali, ax=ax, naslov="Bipartitni graf: 12 riječi i 9 naslova")
    legenda(ax, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    spremi(fig, "02_bipartitni_graf")

    # ------------------------------------------------------------------------------------------------
    naslov("3. Dualnost klasteriranja riječi i dokumenata")
    r, d = naizmjenicno(A_mali, np.array([0, 0, 0, 0, 0, 1, 1, 1, 1]), 2)
    print("Početak = prave teme")
    print("   riječi:   ", opis(r, rijeci_mali, 2))
    print("   dokumenti:", opis(d, dokumenti_mali, 2))

    rng = np.random.default_rng(0)
    for pokusaj in range(5):
        r, d = naizmjenicno(A_mali, rng.integers(0, 2, n_mali), 2)
        print(f"Slučajni početak {pokusaj}: dokumenti", opis(d, dokumenti_mali, 2))

    # ------------------------------------------------------------------------------------------------
    naslov("4. Particioniranje grafa i Laplaceova matrica (teorem 1)")
    L_mali = laplaceova(M_mali)
    I_G = matrica_incidencije(M_mali)
    e = np.ones(len(L_mali))
    x = rng.standard_normal(len(L_mali))
    alfa, beta = 2.5, -1.3
    bi, bj = np.nonzero(np.triu(M_mali))

    # bez riječi "survey" graf se raspada na dvije komponente
    L_bez = laplaceova(matrica_susjedstva(A_mali[[r != "survey" for r in rijeci_mali]]))
    print("najmanje svojstvene vrijednosti od L:             ", np.linalg.eigvalsh(L_mali)[:3])
    print("najmanje svojstvene vrijednosti bez riječi survey:", np.linalg.eigvalsh(L_bez)[:3])

    provjere = {
        "1. L = D - M": np.allclose(L_mali, np.diag(M_mali.sum(axis=1)) - M_mali),
        "2. L = I_G I_G^T": np.allclose(L_mali, I_G @ I_G.T),
        "3. L simetrična i sve svojstvene vrijednosti ≥ 0":
            np.allclose(L_mali, L_mali.T) and np.linalg.eigvalsh(L_mali).min() > -1e-12,
        "4. L e = 0": np.allclose(L_mali @ e, 0),
        "5a. povezan graf: jedna nula u spektru": broj_nula(L_mali) == 1,
        "5b. bez riječi survey (2 komponente): dvije nule": broj_nula(L_bez) == 2,
        "6. x^T L x = Σ E_ij (x_i - x_j)^2":
            np.isclose(x @ L_mali @ x, (M_mali[bi, bj] * (x[bi] - x[bj]) ** 2).sum()),
        "7. (αx+βe)^T L (αx+βe) = α² x^T L x":
            np.isclose((alfa * x + beta * e) @ L_mali @ (alfa * x + beta * e), alfa**2 * (x @ L_mali @ x)),
    }
    print(pd.Series(provjere, name="vrijedi").to_frame())

    # ------------------------------------------------------------------------------------------------
    naslov("5. Rayleighov kvocijent i particijski vektor (teorem 2)")
    oznake = rng.integers(0, 2, len(L_mali))          # slučajna bipartcija svih 21 vrha
    p = np.where(oznake == 0, 1.0, -1.0)
    print(f"p^T L p / p^T p = {p @ L_mali @ p / (p @ p):.6f}")
    print(f"4 cut / n       = {4 * rez(M_mali, oznake) / len(p):.6f}")

    # ------------------------------------------------------------------------------------------------
    naslov("6. Uravnoteženi rezovi: omjerni i normalizirani rez (lema 1, teoremi 3 i 4)")
    stupnjevi = M_mali.sum(axis=1)
    retci = []
    for ime, tezine in [("omjerni rez (weight = 1)", np.ones(len(M_mali))),
                        ("normalizirani rez (weight = stupanj)", stupnjevi)]:
        W = np.diag(tezine)
        q = generalizirani_vektor(oznake, tezine)
        retci.append({"kriterij": ime,
                      "q^T W e": q @ W @ e,
                      "q^T W q - weight(V)": q @ W @ q - tezine.sum(),
                      "q^T L q / q^T W q": (q @ L_mali @ q) / (q @ W @ q),
                      "Q(V1, V2)": Q(M_mali, oznake, tezine)})
    print(pd.DataFrame(retci).set_index("kriterij"))

    b = oznake.astype(bool)                                    # True = V2
    within1 = M_mali[np.ix_(~b, ~b)].sum()                     # svaki unutarnji brid dvaput
    within2 = M_mali[np.ix_(b, b)].sum()
    S = within1 / stupnjevi[~b].sum() + within2 / stupnjevi[b].sum()
    print(f"N = {Q(M_mali, oznake, stupnjevi):.6f}     2 - S = {2 - S:.6f}")

    # relaksirani problem (8) za normalizirani rez (W = D)
    D_mali = np.diag(stupnjevi)
    lam_mali, z_mali = sla.eigh(L_mali, D_mali)        # L z = λ D z
    z2_mali = z_mali[:, 1]
    print("\nnajmanje svojstvene vrijednosti:", lam_mali[:4])
    print("z2^T D e =", np.round(z2_mali @ D_mali @ e, 12), "  (uvjet iz teorema 4)")
    print("Rayleighov kvocijent od z2 =", np.round(z2_mali @ L_mali @ z2_mali / (z2_mali @ D_mali @ z2_mali), 6))

    # ------------------------------------------------------------------------------------------------
    naslov("7. Veza sa singularnom dekompozicijom (SVD)")
    d1_mali, d2_mali = A_mali.sum(axis=1), A_mali.sum(axis=0)
    An_mali = A_mali / np.sqrt(d1_mali)[:, None] / np.sqrt(d2_mali)[None, :]
    U_m, s_m, Vt_m = np.linalg.svd(An_mali)

    print("singularne vrijednosti σ:       ", s_m)
    print("1 - σ:                          ", 1 - s_m)
    print("1 + σ:                          ", 1 + s_m)
    print("svojstvene vrijednosti λ od (9):", lam_mali)

    print("\nu1 ∥ D1^(1/2) e:", np.isclose(kosinus(U_m[:, 0], np.sqrt(d1_mali)), 1),
          "   v1 ∥ D2^(1/2) e:", np.isclose(kosinus(Vt_m[0], np.sqrt(d2_mali)), 1))
    z2_svd = np.concatenate([U_m[:, 1] / np.sqrt(d1_mali), Vt_m[1] / np.sqrt(d2_mali)])
    print("|cos(z2 iz (11), z2 iz generaliziranog problema)| =", round(kosinus(z2_svd, z2_mali), 10))

    # ------------------------------------------------------------------------------------------------
    naslov("9. Mali primjer do kraja: Bipartition")
    rez_mali = bipartition(A_mali)
    if rez_mali.dokumenti[0] != 0:                     # oznake su proizvoljne: neka klaster 0 sadrži c1
        rez_mali = rez_mali._replace(rijeci=1 - rez_mali.rijeci, dokumenti=1 - rez_mali.dokumenti)

    print(f"σ1 = {rez_mali.sigma[0]:.4f},  σ2 = {rez_mali.sigma[1]:.4f}")
    for l in range(2):
        print(f"klaster {l}:  riječi    {', '.join(np.array(rijeci_mali)[rez_mali.rijeci == l])}")
        print(f"            dokumenti {', '.join(np.array(dokumenti_mali)[rez_mali.dokumenti == l])}")

    z2 = rez_mali.Z[:, 0]
    oznake_svih = np.concatenate([rez_mali.rijeci, rez_mali.dokumenti])
    imena_svih = rijeci_mali + dokumenti_mali

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    nacrtaj_bipartitni(A_mali, rijeci_mali, dokumenti_mali, rez_mali.rijeci, rez_mali.dokumenti, ax=ax1,
                       naslov="Ko-klasteri koje daje Bipartition")
    poredak = np.argsort(z2)
    for poz, i in enumerate(poredak):
        ax2.scatter(z2[i], poz, s=70, color=BOJE[oznake_svih[i]], marker="o" if i < m_mali else "s",
                    edgecolors=POZADINA, linewidths=2, zorder=3)
    ax2.set_yticks(range(len(poredak)), [imena_svih[i] for i in poredak])
    ax2.axvline(0, color=OS, lw=1)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("$z_2(i)$")
    ax2.set_title("Elementi vektora $z_2$, sortirano")
    legenda(ax2, 2, loc="lower right")
    fig.tight_layout()
    spremi(fig, "09_bipartition")

    # usporedba s egzaktnim optimumom
    print()
    t0 = time.perf_counter()
    ncut_svi, maske_svi = sve_bipartcije_ncut(M_mali)
    opt_oznake = (maske_svi[ncut_svi.argmin()] >> np.arange(len(M_mali))) & 1
    ncut_spektralno = Q(M_mali, oznake_svih, stupnjevi)

    # Shi i Malik (2000): umjesto k-sredina isprobaj svaki prag na z2 i zadrži najbolji
    pragovi = np.sort(z2)[:-1]
    ncut_pragova = np.array([Q(M_mali, (z2 > t).astype(int), stupnjevi) for t in pragovi])

    print(f"pregledano {len(ncut_svi):,} bipartcija za {time.perf_counter() - t0:.1f} s")
    print(f"donja ograda λ2:                  {lam_mali[1]:.4f}")
    print(f"Bipartition (k-sredine na z2):    {ncut_spektralno:.4f}   "
          f"bolje su samo {(ncut_svi < ncut_spektralno - 1e-12).sum()} bipartcije")
    print(f"najbolji prag na z2 (Shi–Malik):  {ncut_pragova.min():.4f}")
    print(f"egzaktni optimum:                 {ncut_svi.min():.4f}")
    print("optimum:", opis(opt_oznake, imena_svih, 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax1.hist(ncut_svi, bins=np.linspace(0, 2, 161), color=BOJE[0], edgecolor=POZADINA, linewidth=0.5)
    ax1.set_yscale("log")
    ax1.set_xlim(0, 2)
    ax1.set_xlabel("normalizirani rez $\\mathcal{N}(\\mathcal{V}_1, \\mathcal{V}_2)$")
    ax1.set_ylabel("broj bipartcija (log)")
    ax1.set_title("Svih 1 048 575 bipartcija malog grafa")
    ax1.annotate("najbolje bipartcije\n(uvećano desno)", xy=(0.08, 1.2), xytext=(0.15, 3e3), color=TINTA,
                 arrowprops=dict(arrowstyle="-", color=TINTA2, lw=0.8))

    najbolje = np.sort(ncut_svi)[:25]
    rang_spektralno = (ncut_svi < ncut_spektralno - 1e-12).sum() + 1
    ax2.axhline(lam_mali[1], color=TINTA2, lw=1)
    ax2.text(25, lam_mali[1] + 0.004, f"donja ograda λ₂ = {lam_mali[1]:.3f}", ha="right", va="bottom", color=TINTA2)
    ostali = [r for r in range(1, 26) if r not in (1, rang_spektralno)]
    ax2.scatter(ostali, najbolje[np.array(ostali) - 1], s=45, color=BOJE[0], edgecolors=POZADINA, linewidths=1.5,
                zorder=3, label="ostale bipartcije")
    ax2.scatter([1], [najbolje[0]], s=90, color=BOJE[2], edgecolors=POZADINA, linewidths=2, zorder=4,
                label=f"egzaktni optimum ({najbolje[0]:.3f})")
    ax2.scatter([rang_spektralno], [ncut_spektralno], s=90, color=BOJE[1], edgecolors=POZADINA, linewidths=2, zorder=4,
                label=f"Bipartition ({ncut_spektralno:.3f})")
    ax2.set_ylim(0, najbolje.max() * 1.15)
    ax2.set_xlabel("rang bipartcije")
    ax2.set_ylabel("$\\mathcal{N}$")
    ax2.set_title("25 najboljih bipartcija")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    spremi(fig, "09_egzaktni_optimum")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
