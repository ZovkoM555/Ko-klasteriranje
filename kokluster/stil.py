"""Boje, stil grafova i spremanje slika."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# kategorijske boje u fiksnom redoslijedu, tiha mreža i osi
BOJE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
POZADINA, TINTA, TINTA2, PRIGUSENO, MREZA, OS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PLAVA = LinearSegmentedColormap.from_list("plava", [POZADINA, "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])

MAPA_SLIKA = Path(__file__).resolve().parent.parent / "slike"
_prikazi = False


def postavi_stil(prikazi=False):
    """Postavlja stil grafova; ako je prikazi=True, slike se uz spremanje i prikazuju u prozoru."""

    global _prikazi
    _prikazi = prikazi
    plt.rcParams.update({
        "figure.facecolor": POZADINA, "axes.facecolor": POZADINA, "savefig.facecolor": POZADINA,
        "text.color": TINTA, "axes.labelcolor": TINTA2, "axes.edgecolor": OS,
        "xtick.color": PRIGUSENO, "ytick.color": PRIGUSENO, "xtick.labelcolor": TINTA2, "ytick.labelcolor": TINTA2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": MREZA, "grid.linewidth": 1.0, "grid.linestyle": "-", "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=BOJE), "lines.linewidth": 2, "legend.frameon": False,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left", "figure.dpi": 110,
    })


def spremi(fig, ime):
    """Sprema sliku u mapu `slike` (i prikazuje je ako je tako postavljeno u postavi_stil)."""
    
    MAPA_SLIKA.mkdir(exist_ok=True)
    putanja = MAPA_SLIKA / f"{ime}.png"
    fig.savefig(putanja, bbox_inches="tight")
    print(f"[slika spremljena: {putanja.relative_to(MAPA_SLIKA.parent)}]")
    if _prikazi:
        plt.show()
    plt.close(fig)
