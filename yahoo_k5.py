"""Multipartition na skupu Yahoo_K5 (odjeljci 5.4 i 5.6 seminara ko_klasteriranje.pdf).

Pokretanje:  python yahoo_k5.py [--prikazi]
Pri prvom pokretanju skup se preuzima u mapu `data/yahoo_k5` (ako već nije ondje).
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from kokluster.crtanje import slika_blokova, slika_broj_vektora
from kokluster.evaluacija import cistoca, entropija, po_broju_vektora, prikazi
from kokluster.podaci import IMENA_YAHOO, ucitaj_yahoo
from kokluster.stil import postavi_stil, spremi

K = 6

# Rezultat iz Dhillonova rada (tablica 7; tablica 3 u seminaru), za usporedbu
TABLICA7 = np.array([[120, 113, 0, 1, 0, 59], [0, 1175, 0, 0, 136, 0], [19, 95, 4, 73, 5, 1],
                     [1, 6, 217, 0, 0, 0], [0, 0, 273, 0, 0, 0], [2, 0, 0, 40, 0, 0]])
RIJECI7 = ["compani stock financi pr busi wire quote", "film tv emmi comedi hollywood previou entertain",
           "presid washington bill court militari octob violat", "health help pm death famili rate lead",
           "surgeri injuri undergo hospit england recommend discov", "senat clinton campaign house white financ republicn"]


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
    naslov("5.4 Yahoo_K5 (tablice 2 i 3)")
    A, klase, rjecnik = ucitaj_yahoo()
    print(pd.DataFrame({"dokumenata": [A.shape[1], 2340], "riječi": [A.shape[0], 1458],
                        "ne-nula": [A.nnz, 237969]}, index=["ovaj kod", "rad (tablica 1)"]))
    print(pd.DataFrame([pd.Series(klase).value_counts().reindex(IMENA_YAHOO).to_numpy(),
                        [142, 1384, 494, 114, 141, 60]],
                       index=["ovaj kod", "rad (odjeljak 5)"], columns=IMENA_YAHOO))
    print()

    rez = prikazi("Yahoo_K5", A, klase, rjecnik, K, IMENA_YAHOO)          # ℓ = ⌈log2 6⌉ = 3

    print("\nTablica 7 u radu:")
    print(pd.DataFrame(TABLICA7, index=[f"D{j}" for j in range(K)], columns=IMENA_YAHOO))
    for j, rijeci in enumerate(RIJECI7):
        print(f"  W{j}: {rijeci}")
    print(f"  čistoća = {cistoca(TABLICA7):.4f}   entropija = {entropija(TABLICA7):.4f}")

    spremi(slika_blokova(A, rez, "Yahoo_K5, ℓ = 3"), "10_blok_struktura_yahoo")

    # ------------------------------------------------------------------------------------------------
    naslov("5.6 Broj singularnih vektora")
    df = po_broju_vektora(A, klase, K, IMENA_YAHOO)
    print(df)
    ime = f"Yahoo_K5 (k = {K})"
    spremi(slika_broj_vektora(df, K, ["čistoća", "entropija"], ["čistoća (veća je bolja)", "entropija (manja je bolja)"],
                              (0.0, 1.0), 0.03, ime),
           "10_broj_vektora_entropija_yahoo")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
