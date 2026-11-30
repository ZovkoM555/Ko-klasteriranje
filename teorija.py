"""Deerwesterov mali primjer (12 riječi, 9 naslova): bipartitni graf, inducirano klasteriranje,
algoritam Bipartition i usporedba s egzaktnim optimumom normaliziranog reza.

Pokretanje:  python teorija.py [--prikazi]
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from kokluster.algoritam import bipartition
from kokluster.crtanje import legenda, nacrtaj_bipartitni
from kokluster.graf import Q, matrica_susjedstva, naizmjenicno, opis, sve_bipartcije_ncut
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
    naslov("Deerwesterov primjer: matrica riječi–dokumenti i bipartitni graf")
    A_mali, rijeci_mali, dokumenti_mali = mali_primjer()
    m_mali, n_mali = A_mali.shape
    print(pd.DataFrame(A_mali.astype(int), index=rijeci_mali, columns=dokumenti_mali))

    M_mali = matrica_susjedstva(A_mali)
    stupnjevi = M_mali.sum(axis=1)
    print(f"\n{m_mali} riječi, {n_mali} dokumenata, {len(M_mali)} vrhova, {int((A_mali > 0).sum())} bridova")

    fig, ax = plt.subplots(figsize=(6, 5.4))
    nacrtaj_bipartitni(A_mali, rijeci_mali, dokumenti_mali, ax=ax, naslov="Bipartitni graf: 12 riječi i 9 naslova")
    legenda(ax, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    spremi(fig, "02_bipartitni_graf")

    # ------------------------------------------------------------------------------------------------
    naslov("Inducirano klasteriranje (naizmjenični postupak)")
    r, d = naizmjenicno(A_mali, np.array([0, 0, 0, 0, 0, 1, 1, 1, 1]), 2)
    print("Početak = prave teme")
    print("   riječi:   ", opis(r, rijeci_mali, 2))
    print("   dokumenti:", opis(d, dokumenti_mali, 2))

    rng = np.random.default_rng(0)
    for pokusaj in range(5):
        r, d = naizmjenicno(A_mali, rng.integers(0, 2, n_mali), 2)
        print(f"Slučajni početak {pokusaj}: dokumenti", opis(d, dokumenti_mali, 2))

    # ------------------------------------------------------------------------------------------------
    naslov("Bipartition")
    rez_mali = bipartition(A_mali)
    if rez_mali.dokumenti[0] != 0:                     # oznake su proizvoljne: neka klaster 0 sadrži c1
        rez_mali = rez_mali._replace(rijeci=1 - rez_mali.rijeci, dokumenti=1 - rez_mali.dokumenti)

    sigma2 = rez_mali.sigma[1]
    lambda2 = 1 - sigma2                               # donja ograda za normalizirani rez
    print(f"σ1 = {rez_mali.sigma[0]:.4f},  σ2 = {sigma2:.4f},  λ2 = 1 - σ2 = {lambda2:.4f}")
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

    # ------------------------------------------------------------------------------------------------
    naslov("Usporedba s egzaktnim optimumom")
    t0 = time.perf_counter()
    ncut_svi, maske_svi = sve_bipartcije_ncut(M_mali)
    opt_oznake = (maske_svi[ncut_svi.argmin()] >> np.arange(len(M_mali))) & 1
    ncut_spektralno = Q(M_mali, oznake_svih, stupnjevi)

    # Shi i Malik (2000): umjesto k-sredina isprobaj svaki prag na z2 i zadrži najbolji
    pragovi = np.sort(z2)[:-1]
    ncut_pragova = np.array([Q(M_mali, (z2 > t).astype(int), stupnjevi) for t in pragovi])

    print(f"pregledano {len(ncut_svi):,} bipartcija za {time.perf_counter() - t0:.1f} s")
    print(f"donja ograda λ2:                  {lambda2:.4f}")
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
    ax2.axhline(lambda2, color=TINTA2, lw=1)
    ax2.text(25, lambda2 + 0.004, f"donja ograda λ₂ = {lambda2:.3f}", ha="right", va="bottom", color=TINTA2)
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
