"""Bipartitni graf, rezovi, Laplaceova matrica i inducirani klasteri."""
import numpy as np


def matrica_susjedstva(A):
    """M = [[0, A], [A^T, 0]]: prvih m vrhova su riječi, zadnjih n dokumenti."""
    m, n = A.shape
    return np.block([[np.zeros((m, m)), A], [A.T, np.zeros((n, n))]])


def rez(M, oznake):
    """cut(V_1, ..., V_k), jednadžbe (1) i (2); svaki brid se u simetričnoj M pojavljuje dvaput."""
    oznake = np.asarray(oznake)
    return M[oznake[:, None] != oznake[None, :]].sum() / 2


def laplaceova(M):
    return np.diag(M.sum(axis=1)) - M


def matrica_incidencije(M):
    bi, bj = np.nonzero(np.triu(M))            # svaki brid {i, j} točno jednom
    I = np.zeros((M.shape[0], len(bi)))
    I[bi, np.arange(len(bi))] = np.sqrt(M[bi, bj])
    I[bj, np.arange(len(bi))] = -np.sqrt(M[bi, bj])
    return I


def broj_nula(L, tol=1e-10):
    """Broj svojstvenih vrijednosti od L jednakih nuli (= broj komponenti povezanosti)."""
    return int((np.abs(np.linalg.eigvalsh(L)) < tol).sum())


def Q(M, oznake, tezine):
    """Funkcija cilja (7) za bipartciju zadanu oznakama 0 (V1) i 1 (V2)."""
    oznake = np.asarray(oznake)
    c = rez(M, oznake)
    return c / tezine[oznake == 0].sum() + c / tezine[oznake == 1].sum()


def generalizirani_vektor(oznake, tezine):
    """Generalizirani particijski vektor q iz leme 1."""
    eta1, eta2 = tezine[oznake == 0].sum(), tezine[oznake == 1].sum()
    return np.where(oznake == 0, np.sqrt(eta2 / eta1), -np.sqrt(eta1 / eta2))


def inducirani_klasteri_rijeci(A, oznake_dok, k):
    """Riječ ide u klaster dokumenata prema kojem ima najveći zbroj težina bridova."""
    veza = np.column_stack([A[:, oznake_dok == l].sum(axis=1) for l in range(k)])
    return veza.argmax(axis=1)


def inducirani_klasteri_dokumenata(A, oznake_rij, k):
    veza = np.column_stack([A[oznake_rij == l, :].sum(axis=0) for l in range(k)])
    return veza.argmax(axis=1)


def naizmjenicno(A, oznake_dok, k, max_iter=20):
    """Naizmjence računa inducirane klastere riječi i dokumenata dok se ne ustale."""
    for _ in range(max_iter):
        oznake_rij = inducirani_klasteri_rijeci(A, oznake_dok, k)
        nove = inducirani_klasteri_dokumenata(A, oznake_rij, k)
        if np.array_equal(nove, oznake_dok):
            break
        oznake_dok = nove
    return oznake_rij, oznake_dok


def sve_bipartcije_ncut(M, blok=2**16):
    """Normalizirani rez za sve netrivijalne bipartcije; zadnji vrh je uvijek u V2, pa se svaka broji jednom."""
    n = len(M)
    bi, bj = np.nonzero(np.triu(M))
    w = M[bi, bj]
    stup = M.sum(axis=1)
    vrijednosti, maske = [], []
    for pocetak in range(1, 2 ** (n - 1), blok):
        maska = np.arange(pocetak, min(pocetak + blok, 2 ** (n - 1)), dtype=np.int64)
        bitovi = ((maska[:, None] >> np.arange(n)) & 1).astype(bool)      # True = vrh je u V1
        c = (bitovi[:, bi] != bitovi[:, bj]).astype(float) @ w
        w1 = bitovi.astype(float) @ stup
        vrijednosti.append(c / w1 + c / (stup.sum() - w1))
        maske.append(maska)
    return np.concatenate(vrijednosti), np.concatenate(maske)


def kosinus(a, b):
    """|cos| kuta između vektora a i b."""
    return abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)


def opis(oznake, imena, k):
    """Tekstualni opis particije: {imena u klasteru 0} | {imena u klasteru 1} | ..."""
    return "  |  ".join("{" + ", ".join(np.asarray(imena)[oznake == l]) + "}" for l in range(k))
