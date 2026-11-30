"""Odjeljak 10 bilježnice ko_klasteriranje_Dhillon2001.ipynb: Multipartition na skupovima Yahoo_K5 i BBC News.

Pokretanje:  python eksperimenti.py [--prikazi]
Pri prvom pokretanju skupovi se preuzimaju u mapu `data` (ako već nisu ondje).
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score

from kokluster.algoritam import multipartition
from kokluster.crtanje import gustoca
from kokluster.evaluacija import cistoca, entropija, matrica_konfuzije, prikazi
from kokluster.podaci import IMENA_BBC, IMENA_YAHOO, ucitaj_bbc, ucitaj_yahoo
from kokluster.stil import BOJE, OS, PLAVA, POZADINA, TINTA2, postavi_stil, spremi

# Rezultat iz rada (tablica 7), za usporedbu
TABLICA7 = np.array([[120, 113, 0, 1, 0, 59], [0, 1175, 0, 0, 136, 0], [19, 95, 4, 73, 5, 1],
                     [1, 6, 217, 0, 0, 0], [0, 0, 273, 0, 0, 0], [2, 0, 0, 40, 0, 0]])
RIJECI7 = ["compani stock financi pr busi wire quote", "film tv emmi comedi hollywood previou entertain",
           "presid washington bill court militari octob violat", "health help pm death famili rate lead",
           "surgeri injuri undergo hospit england recommend discov", "senat clinton campaign house white financ republicn"]


def naslov(tekst):
    print(f"\n{'=' * 100}\n{tekst}\n{'=' * 100}")


def yahoo():
    naslov("10.1 Yahoo_K5 (tablica 7 u radu)")
    A_yahoo, klase_yahoo, rjecnik_yahoo = ucitaj_yahoo()
    print(pd.DataFrame({"dokumenata": [A_yahoo.shape[1], 2340], "riječi": [A_yahoo.shape[0], 1458],
                        "ne-nula": [A_yahoo.nnz, 237969]}, index=["ovaj kod", "rad (tablica 1)"]))
    print(pd.DataFrame([pd.Series(klase_yahoo).value_counts().reindex(IMENA_YAHOO).to_numpy(),
                        [142, 1384, 494, 114, 141, 60]],
                       index=["ovaj kod", "rad (odjeljak 5)"], columns=IMENA_YAHOO))
    print()

    rez_yahoo = prikazi("Yahoo_K5", A_yahoo, klase_yahoo, rjecnik_yahoo, 6, IMENA_YAHOO)

    print("\nTablica 7 u radu:")
    print(pd.DataFrame(TABLICA7, index=[f"D{j}" for j in range(6)], columns=IMENA_YAHOO))
    for j, rijeci in enumerate(RIJECI7):
        print(f"  W{j}: {rijeci}")
    print(f"  čistoća = {cistoca(TABLICA7):.4f}   entropija = {entropija(TABLICA7):.4f}")
    return A_yahoo, klase_yahoo, rez_yahoo


def bbc():
    naslov("10.2 BBC News (Kaggle)")
    A_bbc, klase_bbc, rjecnik_bbc = ucitaj_bbc()
    print(f"A: {A_bbc.shape[0]} riječi × {A_bbc.shape[1]} dokumenata, {A_bbc.nnz} ne-nula "
          f"(gustoća {100 * A_bbc.nnz / np.prod(A_bbc.shape):.2f} %)")
    print(pd.Series(klase_bbc).value_counts().reindex(IMENA_BBC).to_frame("dokumenata").T)
    print()

    prikazi("BBC News", A_bbc, klase_bbc, rjecnik_bbc, 5, IMENA_BBC)          # ℓ = ⌈log2 5⌉ = 3
    print()
    rez_bbc4 = prikazi("BBC News", A_bbc, klase_bbc, rjecnik_bbc, 5, IMENA_BBC, l=4)
    return A_bbc, klase_bbc, rez_bbc4


def slika_blokova(A_yahoo, rez_yahoo, A_bbc, rez_bbc4):
    """A presložena po ko-klasterima: većina ne-nula elemenata je u dijagonalnim blokovima (W_l, D_l)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, (ime, A, rez_k) in zip(axes, [("Yahoo_K5, ℓ = 3", A_yahoo, rez_yahoo),
                                          ("BBC News, ℓ = 4", A_bbc, rez_bbc4)]):
        po_r, po_d = np.argsort(rez_k.rijeci, kind="stable"), np.argsort(rez_k.dokumenti, kind="stable")
        H = gustoca(A[po_r][:, po_d])
        slika = ax.imshow(H / H.max(), cmap=PLAVA, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                          extent=[0, A.shape[1], A.shape[0], 0])
        for g in np.cumsum(np.bincount(rez_k.rijeci))[:-1]:
            ax.axhline(g, color=BOJE[1], lw=1)
        for g in np.cumsum(np.bincount(rez_k.dokumenti))[:-1]:
            ax.axvline(g, color=BOJE[1], lw=1)
        ax.set_title(f"{ime}: A presložena po ko-klasterima")
        ax.set_xlabel("dokumenti")
        ax.set_ylabel("riječi")
        ax.grid(False)
    fig.colorbar(slika, ax=axes, shrink=0.8, label="relativna gustoća ne-nula u bloku")
    spremi(fig, "10_blok_struktura")


def broj_vektora(skupovi, raspon_l=range(1, 9)):
    naslov("10.3 Koliko singularnih vektora?")
    rezultati_l = {}
    for ime, (A, klase, k, imena) in skupovi.items():
        redovi = []
        for l in raspon_l:
            dok = multipartition(A, k, l=l).dokumenti
            redovi.append({"ℓ": l, "čistoća": cistoca(matrica_konfuzije(klase, dok, imena)),
                           "NMI": normalized_mutual_info_score(klase, dok)})
        rezultati_l[ime] = pd.DataFrame(redovi).set_index("ℓ")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, (ime, df) in zip(axes, rezultati_l.items()):
        k = skupovi[ime][2]
        l_rad = int(np.ceil(np.log2(k)))
        ax.axvline(l_rad, color=OS, lw=1)
        ax.text(l_rad + 0.1, 0.22, "ℓ iz rada", color=TINTA2)
        for boja, mjera in zip(BOJE, ["čistoća", "NMI"]):
            ax.plot(df.index, df[mjera], marker="o", ms=7, color=boja, markeredgecolor=POZADINA, markeredgewidth=2,
                    label=mjera)
        ax.set_title(ime)
        ax.set_xlabel("broj singularnih vektora ℓ")
        ax.set_xticks(list(raspon_l))
        ax.set_ylim(0.2, 1.0)
    axes[0].set_ylabel("vrijednost mjere")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    spremi(fig, "10_broj_vektora")
    print(pd.concat(rezultati_l, axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prikazi", action="store_true", help="prikaži slike u prozoru")
    postavi_stil(parser.parse_args().prikazi)
    np.set_printoptions(precision=4, suppress=True, linewidth=110)
    pd.set_option("display.precision", 4)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    A_yahoo, klase_yahoo, rez_yahoo = yahoo()
    A_bbc, klase_bbc, rez_bbc4 = bbc()
    slika_blokova(A_yahoo, rez_yahoo, A_bbc, rez_bbc4)
    broj_vektora({"Yahoo_K5 (k = 6)": (A_yahoo, klase_yahoo, 6, IMENA_YAHOO),
                  "BBC News (k = 5)": (A_bbc, klase_bbc, 5, IMENA_BBC)})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
