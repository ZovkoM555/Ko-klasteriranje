"""Bilježnica primjer_10_dokumenata.ipynb: Dhillonov Multipartition korak po korak na 10 izmišljenih dokumenata i 50 riječi.

Tri teme: sport (S1–S4), kuhanje (K1–K3) i tehnologija (T1–T3). S4 namjerno miješa sport i tehnologiju,
a osam općih riječi pojavljuje se u člancima iz različitih tema. Algoritam teme ne zna; slova S, K i T služe
samo za provjeru rezultata.

Pokretanje:  python primjer_10_dokumenata.py [--prikazi]
Slike se spremaju u mapu `slike`; uz --prikazi se i prikazuju.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans

from kokluster.graf import kosinus
from kokluster.stil import BOJE, OS, PLAVA, POZADINA, PRIGUSENO, TINTA, TINTA2, postavi_stil, spremi

DOKUMENTI = {
    "S1": ("Derbi na Maksimiru",
           dict(nogomet=3, utakmica=2, gol=2, stadion=2, navijači=2, pobjeda=1, liga=1, igrač=1, grad=1, dan=1)),
    "S2": ("Trener o novoj sezoni",
           dict(trener=3, sezona=2, momčad=2, igrač=2, liga=1, prvenstvo=1, novi=2, godina=1, rezultat=1)),
    "S3": ("Košarkaško prvenstvo",
           dict(košarka=3, prvenstvo=2, utakmica=2, rezultat=2, pobjeda=2, momčad=1, navijači=1, vrijeme=1)),
    "S4": ("Aplikacija za praćenje treninga",
           dict(trener=1, igrač=1, sezona=1, aplikacija=2, mobitel=1, podaci=2, zdravlje=2, korisnik=1, novi=1)),
    "K1": ("Recept za čokoladni kolač",
           dict(recept=2, kolač=3, brašno=2, šećer=2, jaja=2, pećnica=2, tijesto=1, okus=1)),
    "K2": ("Zimska juha od povrća",
           dict(juha=3, povrće=3, začini=2, ulje=1, kuhinja=1, okus=1, zdravlje=2, vrijeme=1, cijena=1)),
    "K3": ("Nedjeljno pečenje",
           dict(pečenje=3, pećnica=2, začini=2, ulje=2, kuhinja=2, recept=1, tijesto=1, dan=1, ljudi=1)),
    "T1": ("Novi mobitel na tržištu",
           dict(mobitel=3, ekran=2, baterija=2, procesor=2, cijena=2, novi=2, korisnik=1, godina=1)),
    "T2": ("Sigurnost podataka na internetu",
           dict(sigurnost=3, podaci=2, internet=2, mreža=2, korisnik=2, softver=1, ljudi=1, program=1)),
    "T3": ("Kako radi algoritam",
           dict(algoritam=3, program=2, softver=2, računalo=2, procesor=1, podaci=1, aplikacija=1, internet=1, vrijeme=1)),
}
RIJECI = ("nogomet utakmica gol trener igrač sezona prvenstvo navijači stadion momčad pobjeda liga košarka rezultat "
          "recept tijesto pećnica brašno šećer jaja kolač juha povrće začini kuhinja ulje pečenje okus "
          "računalo aplikacija mobitel internet podaci program softver procesor mreža korisnik sigurnost ekran baterija algoritam "
          "novi dan vrijeme ljudi godina zdravlje cijena grad").split()


def naslov(tekst):
    print(f"\n{'=' * 100}\n{tekst}\n{'=' * 100}")


def ispisi_matricu(M, decimale=0):
    """Ispis matrice s nulama kao praznim poljem (u bilježnici je boja polja odgovarala veličini broja)."""
    print(M.apply(lambda stupac: stupac.map(lambda v: "" if v == 0 else f"{v:.{decimale}f}")).to_string())


def nacrtaj_tocke(ax, Z_rijeci, Z_dok, boje_r=None, boje_d=None, naslov=""):
    """Riječi (krugovi) i dokumenti (kvadrati) u ravnini z1–z2."""
    zr, zd = Z_rijeci.to_numpy(), Z_dok.to_numpy()
    ax.scatter(zr[:, 0], zr[:, 1], s=30, color=boje_r if boje_r is not None else PRIGUSENO,
               edgecolors=POZADINA, linewidths=1, zorder=3)
    ax.scatter(zd[:, 0], zd[:, 1], s=110, marker="s", color=boje_d if boje_d is not None else TINTA2,
               edgecolors=POZADINA, linewidths=2, zorder=4)
    skupine = {}                                   # riječi s istim koordinatama dobivaju jednu zajedničku oznaku
    for (x, y), r in zip(zr, Z_rijeci.index):
        skupine.setdefault((round(x, 4), round(y, 4)), []).append(r)
    for (x, y), imena in skupine.items():
        ax.annotate(", ".join(imena), (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7, color=TINTA2)
    for (x, y), dd in zip(zd, Z_dok.index):
        ax.annotate(dd, (x, y), xytext=(6, -10), textcoords="offset points", fontsize=10, fontweight="bold", color=TINTA)
    ax.axhline(0, color=OS, lw=1)
    ax.axvline(0, color=OS, lw=1)
    ax.set_xlabel("z1 (iz 2. singularnog para)")
    ax.set_ylabel("z2 (iz 3. singularnog para)")
    ax.set_title(naslov)


def k_sredine_rucno(Z, pocetna, max_iter=50):
    """Lloydov algoritam; vraća konačne oznake i J nakon svake iteracije."""
    C, povijest = pocetna.copy(), []
    for _ in range(max_iter):
        oznake_it = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        C_novo = np.array([Z[oznake_it == c].mean(axis=0) for c in range(len(C))])
        povijest.append(((Z - C_novo[oznake_it]) ** 2).sum())
        if np.allclose(C_novo, C):
            break
        C = C_novo
    return oznake_it, povijest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prikazi", action="store_true", help="prikaži slike u prozoru")
    postavi_stil(parser.parse_args().prikazi)
    np.set_printoptions(precision=4, suppress=True)
    pd.set_option("display.precision", 3)
    pd.set_option("display.max_rows", 60)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)

    dokumenti, rijeci = DOKUMENTI, RIJECI

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 1: dokumenti")
    print(pd.DataFrame([{"oznaka": d, "naslov": ime,
                         "riječi (broj pojavljivanja)": ", ".join(f"{r} {n}" for r, n in broj.items())}
                        for d, (ime, broj) in dokumenti.items()]).set_index("oznaka"))

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 2: matrica riječi–dokumenti A")
    oznake_dok = list(dokumenti)
    A = pd.DataFrame(0, index=rijeci, columns=oznake_dok)
    for d, (_, broj) in dokumenti.items():
        for r, n in broj.items():
            A.loc[r, d] = n
    m, n = A.shape
    print(f"A ima {m} riječi × {n} dokumenata, {int((A > 0).sum().sum())} ne-nula elemenata "
          f"(gustoća {100 * (A > 0).to_numpy().mean():.0f} %)")
    ispisi_matricu(A)

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 3: bipartitni graf i stupnjevi vrhova")
    d1 = A.sum(axis=1)          # stupnjevi riječi
    d2 = A.sum(axis=0)          # stupnjevi dokumenata
    print(d2.to_frame("d2 = duljina dokumenta").T)
    print("Riječi s najvećim stupnjem (pojavljuju se najviše puta):")
    print(d1.sort_values(ascending=False).head(8).to_frame("d1").T)

    fig, ax = plt.subplots(figsize=(7, 11))
    y_r, y_d = np.linspace(1, 0, m), np.linspace(0.97, 0.03, n)
    for i, j in zip(*np.nonzero(A.to_numpy())):
        ax.plot([0, 1], [y_r[i], y_d[j]], color=OS, lw=0.6 * A.iat[i, j], zorder=1)
    ax.scatter(np.zeros(m), y_r, s=40, color=PRIGUSENO, edgecolors=POZADINA, linewidths=1.5, zorder=2)
    ax.scatter(np.ones(n), y_d, s=110, color=PRIGUSENO, marker="s", edgecolors=POZADINA, linewidths=2, zorder=2)
    for i, r in enumerate(rijeci):
        ax.text(-0.04, y_r[i], r, ha="right", va="center", fontsize=8, color=TINTA)
    for j, d in enumerate(oznake_dok):
        ax.text(1.04, y_d[j], f"{d} {dokumenti[d][0]}", ha="left", va="center", fontsize=9, color=TINTA)
    ax.set_xlim(-0.35, 1.9)
    ax.axis("off")
    ax.set_title("Bipartitni graf: riječi (krugovi) i dokumenti (kvadrati); debljina brida = broj pojavljivanja")
    spremi(fig, "p10_03_bipartitni_graf")

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 4: normalizacija A_n = D1^(-1/2) A D2^(-1/2)")
    An = A / np.sqrt(d1.to_numpy())[:, None] / np.sqrt(d2.to_numpy())[None, :]
    for r, d in [("nogomet", "S1"), ("novi", "T1")]:
        print(f"A_n({r}, {d}) = A / sqrt(d1 · d2) = {A.at[r, d]} / sqrt({d1[r]} · {d2[d]}) = {An.at[r, d]:.3f}")
    ispisi_matricu(An, decimale=2)

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 5: singularna dekompozicija od A_n")
    U, sigma, Vt = np.linalg.svd(An.to_numpy(), full_matrices=False)
    V = Vt.T
    print(pd.DataFrame([sigma], index=["σ"], columns=[f"σ{i + 1}" for i in range(len(sigma))]))
    print(f"σ1 = {sigma[0]:.4f}")
    print(f"u1 je proporcionalan s √d1: kosinus kuta = {kosinus(U[:, 0], np.sqrt(d1.to_numpy())):.6f}")
    print(f"v1 je proporcionalan s √d2: kosinus kuta = {kosinus(V[:, 0], np.sqrt(d2.to_numpy())):.6f}")

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 6: koordinate riječi i dokumenata")
    l = 2
    Z_rijeci = pd.DataFrame(U[:, 1:l + 1] / np.sqrt(d1.to_numpy())[:, None], index=rijeci,
                            columns=["z1 (iz u2)", "z2 (iz u3)"])
    Z_dok = pd.DataFrame(V[:, 1:l + 1] / np.sqrt(d2.to_numpy())[:, None], index=oznake_dok,
                         columns=["z1 (iz v2)", "z2 (iz v3)"])
    # predznak singularnog vektora je proizvoljan; okrećemo ga tako da sport ima pozitivne vrijednosti (samo radi čitljivosti)
    predznak = np.sign(Z_dok.loc["S1"].to_numpy())
    Z_rijeci, Z_dok = Z_rijeci * predznak, Z_dok * predznak
    print("Koordinate dokumenata:")
    print(Z_dok.T)

    # koordinata dokumenta = ponderirani prosjek koordinata njegovih riječi, podijeljen sa σ
    print()
    d = "S1"
    rijeci_d = A.index[A[d] > 0]
    tablica = pd.DataFrame({"broj u S1": A.loc[rijeci_d, d],
                            "težina = broj / d2(S1)": A.loc[rijeci_d, d] / d2[d],
                            "x riječi": Z_rijeci.loc[rijeci_d, "z1 (iz u2)"]})
    tablica["težina · x"] = tablica["težina = broj / d2(S1)"] * tablica["x riječi"]
    print(tablica)
    prosjek = tablica["težina · x"].sum()
    print(f"ponderirani prosjek = {prosjek:.4f};  prosjek / σ2 = {prosjek:.4f} / {sigma[1]:.4f} = {prosjek / sigma[1]:.4f}")
    print(f"koordinata dokumenta S1 iz koraka 6: {Z_dok.at[d, 'z1 (iz v2)']:.4f}")

    fig, ax = plt.subplots(figsize=(11, 8))
    nacrtaj_tocke(ax, Z_rijeci, Z_dok, naslov="Riječi (krugovi) i dokumenti (kvadrati) u istoj ravnini")
    spremi(fig, "p10_06_tocke")

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 7: k-sredine na svih 60 točaka")
    Z = np.vstack([Z_rijeci.to_numpy(), Z_dok.to_numpy()])      # 60 × 2: prvo riječi, zatim dokumenti
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Z)
    oznake = kmeans.labels_
    # oznake klastera su proizvoljne; preimenujemo ih redom kojim se prvi put pojavljuju među dokumentima (S1, K1, T1 ...)
    redoslijed = list(dict.fromkeys(oznake[m:]))
    oznake = np.array([redoslijed.index(o) for o in oznake])
    srediste = kmeans.cluster_centers_[redoslijed]
    klaster_rijeci, klaster_dok = oznake[:m], oznake[m:]

    print(pd.DataFrame(srediste, index=[f"središte klastera {c}" for c in range(3)], columns=["z1", "z2"]))

    fig, ax = plt.subplots(figsize=(11, 8))
    nacrtaj_tocke(ax, Z_rijeci, Z_dok, [BOJE[c] for c in klaster_rijeci], [BOJE[c] for c in klaster_dok],
                  "Rezultat k-sredina")
    ax.scatter(srediste[:, 0], srediste[:, 1], s=250, marker="X", color=TINTA, zorder=5)
    rucke = [Line2D([], [], ls="", marker="o", ms=8, color=BOJE[c], label=f"klaster {c}") for c in range(3)]
    rucke += [Line2D([], [], ls="", marker="s", ms=8, color=PRIGUSENO, label="dokument"),
              Line2D([], [], ls="", marker="X", ms=10, color=TINTA, label="središte klastera")]
    ax.legend(handles=rucke, loc="lower left")
    spremi(fig, "p10_07_k_sredine")

    # ------------------------------------------------------------------------------------------------
    naslov("Korak 8: rezultat")
    redovi = []
    for c in range(3):
        r_c = np.array(rijeci)[klaster_rijeci == c]
        d_c = np.array(oznake_dok)[klaster_dok == c]
        unutarnje = A.loc[r_c, d_c].sum(axis=1).sort_values(ascending=False)
        redovi.append({"klaster": c,
                       "dokumenti": ", ".join(f"{d} ({dokumenti[d][0]})" for d in d_c),
                       "broj riječi": len(r_c),
                       "top riječi": ", ".join(unutarnje.index[:6]),
                       "sve riječi": ", ".join(r_c)})
    for red in redovi:
        print(f"klaster {red['klaster']}:")
        for kljuc in ["dokumenti", "broj riječi", "top riječi", "sve riječi"]:
            print(f"  {kljuc}: {red[kljuc]}")

    po_r = np.argsort(klaster_rijeci, kind="stable")
    po_d = np.argsort(klaster_dok, kind="stable")
    A_slozena = A.iloc[po_r, po_d]

    fig, ax = plt.subplots(figsize=(6.5, 11))
    ax.imshow(A_slozena.to_numpy(), cmap=PLAVA, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(n), A_slozena.columns)
    ax.set_yticks(range(m), A_slozena.index, fontsize=7)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    for g in np.cumsum(np.bincount(klaster_rijeci))[:-1]:
        ax.axhline(g - 0.5, color=BOJE[1], lw=1.5)
    for g in np.cumsum(np.bincount(klaster_dok))[:-1]:
        ax.axvline(g - 0.5, color=BOJE[1], lw=1.5)
    ax.grid(False)
    ax.set_title("A presložena po ko-klasterima", pad=28)
    spremi(fig, "p10_08_blokovi")

    unutar = sum(A_slozena.loc[np.array(rijeci)[klaster_rijeci == c],
                               np.array(oznake_dok)[klaster_dok == c]].to_numpy().sum() for c in range(3))
    ukupno = A.to_numpy().sum()
    print(f"težina bridova unutar blokova: {unutar} od {ukupno} ({100 * unutar / ukupno:.0f} %); "
          f"prerezano: {ukupno - unutar}")

    # ================================================================================================
    # Dodatak: cijeli račun s brojkama (do prve iteracije k-sredina)
    # ================================================================================================
    naslov("Dodatak R1. Stupnjevi svih riječi i dokumenata")
    teme = {"sport": rijeci[:14], "kuhanje": rijeci[14:28], "tehnologija": rijeci[28:42], "opće riječi": rijeci[42:]}
    print(pd.DataFrame({"riječi (d1)": [", ".join(f"{r} {d1[r]}" for r in lista) for lista in teme.values()]},
                       index=list(teme)))
    print("d2 (duljine dokumenata):", {k: int(v) for k, v in d2.items()},
          "| ukupno:", int(d2.sum()), "=", int(d1.sum()))

    # ------------------------------------------------------------------------------------------------
    naslov("Dodatak R2. Matrica B = A_n^T A_n")
    B = An.T @ An
    zajednicke = A.index[(A["S1"] > 0) & (A["S3"] > 0)]
    clanovi = " + ".join(f"{A.at[r, 'S1']}·{A.at[r, 'S3']}/{d1[r]}" for r in zajednicke)
    brojnik = sum(A.at[r, "S1"] * A.at[r, "S3"] / d1[r] for r in zajednicke)
    print(f"S1 i S3 dijele riječi: {', '.join(zajednicke)}")
    print(f"B(S1,S3) = [{clanovi}] / √(d2(S1)·d2(S3)) = {brojnik:.4f} / √({d2['S1']}·{d2['S3']}) = "
          f"{brojnik / np.sqrt(d2['S1'] * d2['S3']):.4f}")
    dijag = sum(A.at[r, "S1"] ** 2 / d1[r] for r in A.index[A["S1"] > 0])
    print(f"B(S1,S1) = Σ A(i,S1)² / d1(i) / d2(S1) = {dijag:.4f} / {d2['S1']} = {dijag / d2['S1']:.4f}")
    ispisi_matricu(B, decimale=3)

    # ------------------------------------------------------------------------------------------------
    naslov("Dodatak R3. Svojstvene vrijednosti i vektori od B")
    lam_B, V_B = np.linalg.eigh(B.to_numpy())
    poredak = np.argsort(-lam_B)
    lam_B, V_B = lam_B[poredak], V_B[:, poredak]
    V_B = V_B * np.sign(V_B[0])            # predznak je proizvoljan: neka je vrijednost za S1 pozitivna (kao u koraku 6)

    print(pd.DataFrame([lam_B, np.sqrt(np.clip(lam_B, 0, None)), sigma],
                       index=["svojstvena vrijednost od B", "σ = √(svojstvena vrijednost)", "σ iz koraka 5"],
                       columns=[f"{i + 1}." for i in range(n)]))
    v1 = V_B[:, 0]
    print(f"v1 = √d2 / ‖√d2‖: {np.allclose(v1, np.sqrt(d2) / np.linalg.norm(np.sqrt(d2)))}")
    print(pd.DataFrame(V_B[:, :3], index=oznake_dok, columns=["v1", "v2", "v3"]).T)

    # ------------------------------------------------------------------------------------------------
    naslov("Dodatak R4. Lijevi singularni vektori i koordinate riječi")
    r = "nogomet"
    u2_r = An.loc[r] @ V_B[:, 1] / np.sqrt(lam_B[1])
    print(f"u2({r}) = A_n({r}, S1) · v2(S1) / σ2 = {An.at[r, 'S1']:.4f} · {V_B[0, 1]:.4f} / "
          f"{np.sqrt(lam_B[1]):.4f} = {u2_r:.4f}")
    print(f"x({r}) = u2 / √d1 = {u2_r:.4f} / √{d1[r]} = {u2_r / np.sqrt(d1[r]):.4f}")

    U_B = An.to_numpy() @ V_B[:, 1:3] / np.sqrt(lam_B[1:3])
    racun_rijeci = pd.DataFrame({"d1": d1, "u2": U_B[:, 0], "u3": U_B[:, 1],
                                 "z1 = u2/√d1": U_B[:, 0] / np.sqrt(d1.to_numpy()),
                                 "z2 = u3/√d1": U_B[:, 1] / np.sqrt(d1.to_numpy())}, index=rijeci)
    print("isto kao koordinate iz koraka 6:", np.allclose(racun_rijeci.iloc[:, 3:].to_numpy(), Z_rijeci.to_numpy()))
    print(racun_rijeci.round(4))

    # ------------------------------------------------------------------------------------------------
    naslov("Dodatak R5. Koordinate dokumenata")
    racun_dok = pd.DataFrame({"d2": d2, "v2": V_B[:, 1], "v3": V_B[:, 2],
                              "z1 = v2/√d2": V_B[:, 1] / np.sqrt(d2.to_numpy()),
                              "z2 = v3/√d2": V_B[:, 2] / np.sqrt(d2.to_numpy())}, index=oznake_dok)
    print(f"S1: z1 = {V_B[0, 1]:.4f} / √{d2['S1']} = {V_B[0, 1] / np.sqrt(d2['S1']):.4f},   "
          f"z2 = {V_B[0, 2]:.4f} / √{d2['S1']} = {V_B[0, 2] / np.sqrt(d2['S1']):.4f}")
    print("isto kao koordinate iz koraka 6:", np.allclose(racun_dok.iloc[:, 3:].to_numpy(), Z_dok.to_numpy()))
    print(racun_dok.round(4))

    # ------------------------------------------------------------------------------------------------
    naslov("Dodatak R6. Prva iteracija k-sredina")
    imena_tocaka = rijeci + oznake_dok
    rng_k = np.random.default_rng(0)
    pocetne = rng_k.choice(len(Z), 3, replace=False)
    C0 = Z[pocetne].copy()
    print(pd.DataFrame(C0, index=[f"c{c} = {imena_tocaka[i]}" for c, i in enumerate(pocetne)],
                       columns=["z1", "z2"]).round(4))

    # 1. pridruživanje: kvadrati udaljenosti svih 60 točaka do 3 središta
    udaljenosti = ((Z[:, None, :] - C0[None, :, :]) ** 2).sum(axis=2)
    pridruzeno = udaljenosti.argmin(axis=1)

    t = imena_tocaka.index("S2")
    zagrada = lambda v: f"({v:.4f})" if v < 0 else f"{v:.4f}"
    print(f"Primjer, dokument S2 = ({Z[t, 0]:.4f}, {Z[t, 1]:.4f})")
    for c in range(3):
        print(f"  d²(S2, c{c}) = ({Z[t, 0]:.4f} − {zagrada(C0[c, 0])})² + ({Z[t, 1]:.4f} − {zagrada(C0[c, 1])})² "
              f"= {udaljenosti[t, c]:.5f}")
    print(f"  najbliže je c{pridruzeno[t]}")

    tablica_k = pd.DataFrame(udaljenosti, index=imena_tocaka, columns=["d² do c0", "d² do c1", "d² do c2"])
    tablica_k["pridruženo"] = [f"c{c}" for c in pridruzeno]
    print(tablica_k.to_string(float_format=lambda v: f"{v:.5f}"))

    # 2. pomak središta: prosjek pridruženih točaka
    C1 = np.array([Z[pridruzeno == c].mean(axis=0) for c in range(3)])
    J0 = udaljenosti[np.arange(len(Z)), pridruzeno].sum()
    J1 = ((Z - C1[pridruzeno]) ** 2).sum()

    print()
    for c in range(3):
        clanovi = np.array(imena_tocaka)[pridruzeno == c]
        print(f"c{c}: {len(clanovi)} točaka; dokumenti: {', '.join(d for d in clanovi if d in oznake_dok)}")
        print(f"     novo središte = prosjek = ({C1[c, 0]:.4f}, {C1[c, 1]:.4f})   "
              f"(staro: ({C0[c, 0]:.4f}, {C0[c, 1]:.4f}))")
    print(f"\nzbroj kvadrata udaljenosti J: {J0:.4f} sa starim središtima, {J1:.4f} s novima")

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(Z[:m, 0], Z[:m, 1], s=30, color=[BOJE[c] for c in pridruzeno[:m]], edgecolors=POZADINA, linewidths=1,
               zorder=3)
    ax.scatter(Z[m:, 0], Z[m:, 1], s=110, marker="s", color=[BOJE[c] for c in pridruzeno[m:]],
               edgecolors=POZADINA, linewidths=2, zorder=4)
    for (x, y), dd in zip(Z[m:], oznake_dok):
        ax.annotate(dd, (x, y), xytext=(6, -10), textcoords="offset points", fontsize=10, fontweight="bold", color=TINTA)
    for c in range(3):
        ax.annotate("", xy=C1[c], xytext=C0[c], arrowprops=dict(arrowstyle="->", color=TINTA, lw=1.5), zorder=5)
    ax.scatter(C0[:, 0], C0[:, 1], s=200, marker="X", color=PRIGUSENO, zorder=5)
    ax.scatter(C1[:, 0], C1[:, 1], s=250, marker="X", color=TINTA, zorder=6)
    for c in range(3):
        ax.annotate(f"c{c}", C1[c], xytext=(8, 6), textcoords="offset points", fontsize=11, fontweight="bold",
                    color=TINTA)
    rucke = [Line2D([], [], ls="", marker="o", ms=8, color=BOJE[c], label=f"pridruženo c{c}") for c in range(3)]
    rucke += [Line2D([], [], ls="", marker="X", ms=10, color=PRIGUSENO, label="početno središte"),
              Line2D([], [], ls="", marker="X", ms=11, color=TINTA, label="središte nakon 1. iteracije")]
    ax.legend(handles=rucke, loc="lower left")
    ax.axhline(0, color=OS, lw=1)
    ax.axvline(0, color=OS, lw=1)
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    ax.set_title("Prva iteracija k-sredina: pridruživanje i pomak središta")
    spremi(fig, "p10_r6_prva_iteracija")

    # daljnje iteracije do konvergencije
    print()
    oznake_rucno, povijest = k_sredine_rucno(Z, C0)
    print(pd.DataFrame({"J nakon iteracije": povijest},
                       index=pd.Index(range(1, len(povijest) + 1), name="iteracija")).round(4))
    isto = len({(a, b) for a, b in zip(oznake_rucno, oznake)}) == 3
    print("konačni klasteri jednaki rezultatu iz koraka 7:", isto)

    rng_losi = np.random.default_rng(1)
    losa_pocetna = rng_losi.choice(len(Z), 3, replace=False)
    _, povijest_losa = k_sredine_rucno(Z, Z[losa_pocetna])
    print(f"drugi nasumični početak ({', '.join(imena_tocaka[i] for i in losa_pocetna)}): "
          f"konačni J = {povijest_losa[-1]:.4f}, broj iteracija: {len(povijest_losa)} (lokalni minimum)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
