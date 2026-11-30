"""Zajedničke funkcije za crtanje grafova i matrica."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .stil import BOJE, OS, PLAVA, POZADINA, PRIGUSENO, TINTA, TINTA2


def legenda(ax, k=0, **kwargs):
    """Boje = klasteri, oblik = vrsta vrha (riječ ili dokument)."""

    rucke = [Line2D([], [], ls="", marker="o", ms=8, color=BOJE[l], label=f"klaster {l}") for l in range(k)]
    rucke += [Line2D([], [], ls="", marker="o", ms=8, color=PRIGUSENO, label="riječ"),
              Line2D([], [], ls="", marker="s", ms=8, color=PRIGUSENO, label="dokument")]
    ax.legend(handles=rucke, **kwargs)


def nacrtaj_bipartitni(A, rijeci, dokumenti, oznake_r=None, oznake_d=None, ax=None, naslov=""):
    """Riječi lijevo (krugovi), dokumenti desno (kvadrati); boja vrha = klaster, debljina brida = težina."""

    m, n = A.shape
    ax = ax or plt.gca()
    y_r, y_d = np.linspace(1, 0, m), np.linspace(1, 0, n)

    for i, j in zip(*np.nonzero(A)):
        ax.plot([0, 1], [y_r[i], y_d[j]], color=OS, lw=0.8 * A[i, j], zorder=1)

    boje_r = PRIGUSENO if oznake_r is None else [BOJE[l] for l in oznake_r]
    boje_d = PRIGUSENO if oznake_d is None else [BOJE[l] for l in oznake_d]
    ax.scatter(np.zeros(m), y_r, s=150, c=boje_r, marker="o", edgecolors=POZADINA, linewidths=2, zorder=2)
    ax.scatter(np.ones(n), y_d, s=150, c=boje_d, marker="s", edgecolors=POZADINA, linewidths=2, zorder=2)

    for i, r in enumerate(rijeci):
        ax.text(-0.06, y_r[i], r, ha="right", va="center", color=TINTA)
    for j, d in enumerate(dokumenti):
        ax.text(1.06, y_d[j], f"{d}", ha="left", va="center", color=TINTA)
        
    ax.set_xlim(-0.55, 1.3)
    ax.axis("off")
    ax.set_title(naslov)


def gustoca(B, binova=110):
    """Udio ne-nula elemenata u svakom od binova × binova jednakih blokova rijetke matrice."""

    B = B.tocoo()
    H, _, _ = np.histogram2d(B.row, B.col, bins=binova, range=[[0, B.shape[0]], [0, B.shape[1]]])
    return H / ((B.shape[0] / binova) * (B.shape[1] / binova))


def slika_blokova(A, rez_k, naslov):
    """A presložena po ko-klasterima: većina ne-nula elemenata je u dijagonalnim blokovima (W_l, D_l)."""

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    po_r, po_d = np.argsort(rez_k.rijeci, kind="stable"), np.argsort(rez_k.dokumenti, kind="stable")
    H = gustoca(A[po_r][:, po_d])

    slika = ax.imshow(H / H.max(), cmap=PLAVA, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                      extent=[0, A.shape[1], A.shape[0], 0])
    
    for g in np.cumsum(np.bincount(rez_k.rijeci))[:-1]:
        ax.axhline(g, color=BOJE[1], lw=1)
    for g in np.cumsum(np.bincount(rez_k.dokumenti))[:-1]:
        ax.axvline(g, color=BOJE[1], lw=1)

    ax.set_title(f"{naslov}: A presložena po ko-klasterima")
    ax.set_xlabel("dokumenti")
    ax.set_ylabel("riječi")
    ax.grid(False)
    fig.colorbar(slika, ax=ax, shrink=0.8, label="relativna gustoća ne-nula u bloku")

    return fig


def slika_broj_vektora(df, k, mjere, oznake, ylim, y_teksta, naslov):
    """Mjere kvalitete (stupci od df) u ovisnosti o broju singularnih vektora ℓ (indeks od df)."""

    fig, ax = plt.subplots(figsize=(7, 4.3))
    l_rad = int(np.ceil(np.log2(k)))
    ax.axvline(l_rad, color=OS, lw=1)
    ax.text(l_rad + 0.1, y_teksta, "ℓ iz rada", color=TINTA2)

    for boja, mjera, oznaka in zip(BOJE, mjere, oznake):
        ax.plot(df.index, df[mjera], marker="o", ms=7, color=boja, markeredgecolor=POZADINA,
                markeredgewidth=2, label=oznaka)
        
    ax.set_title(naslov)
    ax.set_xlabel("broj singularnih vektora ℓ")
    ax.set_ylabel("vrijednost mjere")
    ax.set_xticks(list(df.index))
    ax.set_ylim(*ylim)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    
    return fig
