# Ko-klasteriranje dokumenata i riječi

Kod uz seminarski rad [Ko_klasteriranje_seminar.pdf](Ko_klasteriranje_seminar.pdf) (Emil Baltić Hrsan, Marko Cindrić, Marko Ćiril Zovko).

Projekt implementira metodu iz rada

> I. S. Dhillon. *Co-clustering documents and words using bipartite spectral graph partitioning.* KDD 2001.

Kolekcija dokumenata prikazuje se kao bipartitni graf riječi i dokumenata. Dokumenti i riječi grupiraju se istovremeno
traženjem particije grafa s malim normaliziranim rezom. Taj je problem NP-potpun, pa se rješava njegova spektralna relaksacija:
singularni vektori normalizirane matrice riječi-dokumenti `A_n = D1^(-1/2) A D2^(-1/2)` daju točke na kojima k-sredine
određuju ko-klastere (algoritmi *Bipartition* i *Multipartition*).

## Instalacija

Potreban je Python 3.10 ili noviji.

```
pip install -r requirements.txt
```

## Pokretanje

Svaka skripta ispisuje rezultate u konzolu i sprema slike u mapu `slike/`. Uz opciju `--prikazi` slike se i otvaraju u prozoru.

| Skripta | Što radi | Odjeljak rada |
|---|---|---|
| `python deerwester.py` | Deerwesterov mali primjer (12 riječi, 9 naslova): inducirano klasteriranje, *Bipartition* i usporedba s egzaktnim optimumom od svih 1 048 575 bipartcija | 5, 5.1, 5.2 |
| `python yahoo_k5.py` | *Multipartition* na skupu Yahoo_K5 (2340 članaka, 6 rubrika) i usporedba s rezultatima iz originalnog rada | 5.4, 5.6 |
| `python bbc_news.py` | *Multipartition* na skupu BBC News (2225 članaka, 5 rubrika) s ℓ = 3 i ℓ = 4 singularna vektora | 5.5, 5.6 |

Pri prvom pokretanju `yahoo_k5.py` i `bbc_news.py` preuzimaju skupove podataka u mapu `data/` (Yahoo_K5 s Internet Archivea,
BBC News s Kagglea), pa je potrebna internetska veza. Kasnija pokretanja koriste spremljene datoteke.

## Struktura

```
kokluster/          paket s implementacijom
    algoritam.py    normalizacija, SVD, Bipartition i Multipartition
    graf.py         bipartitni graf, rezovi, inducirani klasteri, pretraživanje svih bipartcija
    evaluacija.py   matrica konfuzije, čistoća, entropija, najvažnije riječi klastera
    podaci.py       Deerwesterov primjer i učitavanje skupova Yahoo_K5 i BBC News
    crtanje.py      crtanje bipartitnog grafa, blok-strukture i mjera kvalitete
    stil.py         boje, stil grafova i spremanje slika
deerwester.py, yahoo_k5.py, bbc_news.py    skripte (vidi gore)
data/               skupovi podataka (preuzimaju se automatski)
slike/              slike koje generiraju skripte
```

## Korištenje na vlastitim podacima

```python
from kokluster import multipartition

rez = multipartition(A, k=4)       # A: matrica riječi × dokumenti, bez praznih redaka i stupaca
rez.rijeci, rez.dokumenti          # oznaka klastera za svaku riječ i svaki dokument
```
