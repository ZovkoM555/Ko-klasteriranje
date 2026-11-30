"""Skupovi podataka: Deerwesterov mali primjer, Yahoo_K5 (Boley) i BBC News (Kaggle)."""
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

MAPA_PODATAKA = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Mali primjer: Deerwester i sur. (1990), 12 riječi × 9 naslova
# ---------------------------------------------------------------------------
NASLOVI_MALI = {
    "c1": "Human machine interface for ABC computer applications",
    "c2": "A survey of user opinion of computer system response time",
    "c3": "The EPS user interface management system",
    "c4": "System and human system engineering testing of EPS",
    "c5": "Relation of user perceived response time to error measurement",
    "m1": "The generation of random, binary, ordered trees",
    "m2": "The intersection graph of paths in trees",
    "m3": "Graph minors IV: Widths of trees and well-quasi-ordering",
    "m4": "Graph minors: A survey",
}
RIJECI_MALI = ["human", "interface", "computer", "user", "system", "response",
               "time", "EPS", "survey", "trees", "graph", "minors"]


def tokeni(tekst):
    return re.findall(r"[a-z]+", tekst.lower())


def mali_primjer():
    """Vraća (A, riječi, dokumenti); A[i, j] = broj pojavljivanja riječi i u naslovu j."""

    A = np.array([[tokeni(t).count(r.lower()) for t in NASLOVI_MALI.values()] for r in RIJECI_MALI], dtype=float)
    return A, list(RIJECI_MALI), list(NASLOVI_MALI)


# ---------------------------------------------------------------------------
# Preuzimanje
# ---------------------------------------------------------------------------
def preuzmi(url, cilj, pokusaja=3):
    for pokusaj in range(pokusaja):
        try:
            with urllib.request.urlopen(url, timeout=120) as odgovor:
                cilj.write_bytes(odgovor.read())
            return
        except OSError as greska:
            if pokusaj == pokusaja - 1:
                raise RuntimeError(f"Preuzimanje nije uspjelo: {url} ({greska})") from greska
            time.sleep(5)


# ---------------------------------------------------------------------------
# Yahoo_K5 (tablica 7 u radu)
# ---------------------------------------------------------------------------
WAYBACK = "http://web.archive.org/web/"
IZVORI_YAHOO = {
    "matrix.sparse": WAYBACK + "20100710004341id_/http://www-users.cs.umn.edu/~boley/ftp/PDDPdata/k5/matrix.sparse",
    "words.list": WAYBACK + "20100710004908id_/http://www-users.cs.umn.edu/~boley/ftp/PDDPdata/k5/words.list",
    "doc.labeled": WAYBACK + "20100716025103id_/http://www-users.cs.umn.edu/%7Eboley/ftp/PDDPdata/doc-K/doc.labeled",
}
RUBRIKE_YAHOO = {"B": "Business", "E": "Entertainment", "H": "Health", "P": "Politics", "S": "Sports", "T": "Tech"}
IMENA_YAHOO = list(RUBRIKE_YAHOO.values())


def ucitaj_yahoo(mapa=MAPA_PODATAKA / "yahoo_k5"):
    """Vraća (A, klase, rječnik); A je rijetka matrica riječi × dokumenti, kao u radu."""

    mapa.mkdir(parents=True, exist_ok=True)
    for ime, url in IZVORI_YAHOO.items():
        if not (mapa / ime).exists():
            print("preuzimam", ime)
            preuzmi(url, mapa / ime)

    # matrix.sparse: retci "dokument riječ broj" (indeksi od 1)
    trojke = np.loadtxt(mapa / "matrix.sparse", dtype=int)
    rjecnik = np.array((mapa / "words.list").read_text().split())
    A = sp.csr_matrix((trojke[:, 2].astype(float), (trojke[:, 1] - 1, trojke[:, 0] - 1)),
                      shape=(len(rjecnik), trojke[:, 0].max()))

    # doc.labeled: "redni broj, oznaka, URL"; prvo slovo oznake je rubrika (Entertainment ima i podrubrike, npr. Ef = film)
    klase = np.array([RUBRIKE_YAHOO[redak.split()[1][0]] for redak in (mapa / "doc.labeled").read_text().splitlines()])
    return A, klase, rjecnik


# ---------------------------------------------------------------------------
# BBC News (Kaggle)
# ---------------------------------------------------------------------------
URL_BBC = "https://www.kaggle.com/api/v1/datasets/download/yufengdev/bbc-fulltext-and-category"
IMENA_BBC = ["business", "entertainment", "politics", "sport", "tech"]


def ucitaj_bbc(mapa=MAPA_PODATAKA / "bbc", min_df=0.002, max_df=0.15):
    """Vraća (A, klase, rječnik); uklanja duplikate, stop-riječi te prerijetke i preučestale riječi."""

    mapa.mkdir(parents=True, exist_ok=True)
    if not (mapa / "bbc-text.csv").exists():
        print("preuzimam", URL_BBC)
        preuzmi(URL_BBC, mapa / "bbc.zip")
        with zipfile.ZipFile(mapa / "bbc.zip") as arhiva:
            (mapa / "bbc-text.csv").write_bytes(arhiva.read("bbc-text.csv"))

    bbc = pd.read_csv(mapa / "bbc-text.csv")
    print(f"{len(bbc)} članaka, od toga {bbc.duplicated('text').sum()} duplikata")
    bbc = bbc.drop_duplicates("text").reset_index(drop=True)

    vek = CountVectorizer(stop_words="english", min_df=min_df, max_df=max_df)
    X = vek.fit_transform(bbc.text)                      # dokumenti × riječi
    neprazni = X.getnnz(axis=1) > 0
    A = sp.csr_matrix(X[neprazni].T, dtype=float)        # riječi × dokumenti
    klase = bbc.category.to_numpy()[neprazni]
    
    return A, klase, vek.get_feature_names_out()
