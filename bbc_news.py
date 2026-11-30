"""Multipartition na skupu BBC News (odjeljci 5.5 i 5.6 seminara ko_klasteriranje.pdf).

Pokretanje:  python bbc_news.py [--prikazi]
Pri prvom pokretanju skup se preuzima u mapu `data/bbc` (ako već nije ondje).
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from kokluster.crtanje import slika_blokova, slika_broj_vektora
from kokluster.evaluacija import po_broju_vektora, prikazi
from kokluster.podaci import IMENA_BBC, ucitaj_bbc
from kokluster.stil import postavi_stil, spremi

K = 5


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
    naslov("5.5 BBC News (tablice 4 i 5)")
    A, klase, rjecnik = ucitaj_bbc()
    print(f"A: {A.shape[0]} riječi × {A.shape[1]} dokumenata, {A.nnz} ne-nula "
          f"(gustoća {100 * A.nnz / np.prod(A.shape):.2f} %)")
    print(pd.Series(klase).value_counts().reindex(IMENA_BBC).to_frame("dokumenata").T)
    print()

    prikazi("BBC News", A, klase, rjecnik, K, IMENA_BBC)                  # l = ⌈log2 5⌉ = 3
    print()
    rez4 = prikazi("BBC News", A, klase, rjecnik, K, IMENA_BBC, l=4)

    spremi(slika_blokova(A, rez4, "BBC News, ℓ = 4"), "10_blok_struktura_bbc")

    # ------------------------------------------------------------------------------------------------
    naslov("5.6 Broj singularnih vektora")
    df = po_broju_vektora(A, klase, K, IMENA_BBC)
    print(df)
    ime = f"BBC News (k = {K})"
    spremi(slika_broj_vektora(df, K, ["čistoća", "entropija"], ["čistoća (veća je bolja)", "entropija (manja je bolja)"],
                              (0.0, 1.0), 0.03, ime),
           "10_broj_vektora_entropija_bbc")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
