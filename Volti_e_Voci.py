import os
from pathlib import Path

os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
import cv2
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

K = 2                                   # sempre 2 gruppi: uomo/donna (genere), alta/bassa attivazione (emozioni)
PESO_PITCH = 3.0                        # il pitch conta 3 volte le altre feature della voce
# Le 5 emozioni usate sono raggruppate in due classi (alta / bassa attivazione) che servono solo a valutare i 2 gruppi trovati.
# Il disgusto (DIS), sesta emozione di CREMA-D, è escluso dall'analisi.
EMOZIONI_ALTE = ["ANG", "HAP", "FEA"]   # rabbia, gioia, paura
EMOZIONI_BASSE = ["NEU", "SAD"]         # neutro, tristezza
EMOZIONI = EMOZIONI_ALTE + EMOZIONI_BASSE
NOMI_EMOZIONI = {"ANG": "rabbia", "HAP": "gioia", "FEA": "paura", "NEU": "neutro", "SAD": "tristezza"}

# colori: blu/arancio = alta/bassa attivazione; rosso/blu = donna/uomo;
# blu scuro/giallo/verde = volti/voci/combinato; arancio = volti contro voci;
# grigio = senza etichetta; nero = riferimenti (centri, confine, caso)
COLORI_CLASSI = ["tab:blue", "tab:orange"]
COLORI_GENERE = ["tab:red", "tab:blue"]            # donna, uomo
COLORI_SPAZI = {"Volti": "#164E85", "Voci": "#E8DC47", "Combinato": "#7F9566"}
COLORE_VOLTI_VOCI = "#FF914D"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

CARTELLA = Path(__file__).resolve().parent
DATI = CARTELLA / "CREMA-D"
OUT = CARTELLA / "risultati"
OUT.mkdir(exist_ok=True)


def salva(fig, nome):
    """Salva il grafico in "risultati", lo chiude e ne stampa il nome."""
    fig.tight_layout()
    fig.savefig(OUT / nome, dpi=150)
    plt.close(fig)
    print(f"  {nome}")


# =============================================================================
# 1. FEATURE: DA VOLTO E VOCE A NUMERI
# =============================================================================
def trova_volto(video):
    """Fotogramma più vicino al centro del video con un volto, e il riquadro (x, y, w, h) del volto."""
    cap = cv2.VideoCapture(str(video))                  # legge tutti i fotogrammi in grigio
    fotogrammi = []
    ok, frame = cap.read()
    while ok:
        fotogrammi.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        ok, frame = cap.read()
    cap.release()

    rilevatore = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    centro = len(fotogrammi) // 2
    for i in sorted(range(len(fotogrammi)), key=lambda i: abs(i - centro)):   # dal centro verso i bordi
        volti = rilevatore.detectMultiScale(fotogrammi[i], 1.1, 5, minSize=(60, 60))
        if len(volti) > 0:
            return fotogrammi[i], max(volti, key=lambda v: v[2] * v[3])     # il volto più grande


def ritaglia_volto(gray, riquadro):
    """Ritaglio senza sfondo e capelli, 64x64, con istogramma equalizzato (meno effetto luce)."""
    x, y, w, h = riquadro
    volto = gray[y + int(0.15 * h): y + int(0.95 * h), x + int(0.12 * w): x + int(0.88 * w)]
    return cv2.equalizeHist(cv2.resize(volto, (64, 64)))


def hog_volto(volto, disegno=False):
    """HOG: istogrammi delle orientazioni dei bordi in celle di 8x8 pixel."""
    return hog(volto / 255.0, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=disegno)


def carica_audio(file):
    """Audio a 16 kHz senza i silenzi iniziali e finali."""
    y, sr = librosa.load(file, sr=16000)
    return librosa.effects.trim(y, top_db=30)[0], sr


def pitch_parlato(y, sr):
    """Pitch frame per frame (YIN), NaN nel 40% dei frame con meno energia (pause)."""
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr)
    energia = librosa.feature.rms(y=y)[0]
    return np.where(energia > np.percentile(energia, 40), f0, np.nan), energia


def feature_voce(file):
    """28 numeri: media e dev. std. degli MFCC 1-12 (timbro), pitch e energia (media e variabilità)."""
    y, sr = carica_audio(file)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)[1:]       # l'MFCC 0 è solo il volume
    f0, energia = pitch_parlato(y, sr)
    f0 = np.log2(f0[np.isfinite(f0)])                            # tratti parlati, in ottave
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1),
                           [np.median(f0), np.std(f0)],              # colonne 24 e 25: pitch
                           [np.log(energia.mean()), np.log(energia.std())]])


def estrai_clip(wav):
    """HOG del volto e feature della voce di una clip (video e audio hanno lo stesso nome)."""
    gray, riquadro = trova_volto(DATI / "VideoFlash" / f"{wav.stem}.flv")
    return hog_volto(ritaglia_volto(gray, riquadro)), feature_voce(wav)


# =============================================================================
# 2. ESTRAZIONE DA TUTTE LE CLIP
# =============================================================================
clip = sorted((DATI / "AudioWAV").glob("*.wav"))
print(f"Estrazione delle feature da {len(clip)} clip (qualche minuto)...")
risultati = Parallel(n_jobs=-1)(delayed(estrai_clip)(wav) for wav in clip)   # in parallelo su tutti i core

nomi = [wav.stem for wav in clip]                        # es. "1001_DFA_ANG_XX"
hogs = np.array([volto for volto, voce in risultati])    # una riga per clip
voci = np.array([voce for volto, voce in risultati])

# dal nome del file: attore, frase, emozione, intensità; dal CSV: il sesso di ogni attore
info = pd.DataFrame([nome.split("_") for nome in nomi], columns=["attore", "frase", "emozione", "intensita"])
info["attore"] = info["attore"].astype(int)
demografia = pd.read_csv(DATI / "VideoDemographics.csv", index_col="ActorID")
sesso_attore = demografia["Sex"].map({"Male": "uomo", "Female": "donna"})
print(f"Clip: {len(info)}  ({info['attore'].nunique()} attori)")
print(f"\nGrafici salvati in {OUT}:")


# =============================================================================
# 3. K-MEANS E VALUTAZIONE
# =============================================================================
def kmeans(X):
    """K-means con k-means++ e 30 ripartenze: tiene la soluzione con la SSD più bassa."""
    return KMeans(n_clusters=K, n_init=30, random_state=0).fit_predict(X)


def prepara_volti(H):
    """HOG standardizzato e ridotto a 50 dimensioni con la PCA."""
    return PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(H))


def prepara_voci(V):
    """Voce standardizzata, con il pitch che pesa di più."""
    X = StandardScaler().fit_transform(V)
    X[:, [24, 25]] *= PESO_PITCH
    return X


def combina(X_volti, X_voci):
    """Volti e voci affiancati, ognuno diviso per la sua varianza totale così pesano uguale."""
    X_volti = X_volti / np.sqrt(X_volti.var(axis=0).sum())
    X_voci = X_voci / np.sqrt(X_voci.var(axis=0).sum())
    return np.hstack([X_volti, X_voci])


def abbina(cluster, etichetta):
    """Scambia i nomi 0/1 dei cluster se migliora l'accordo; restituisce la quota e i cluster come etichette."""
    valori = np.unique(etichetta)                       # es. ["donna", "uomo"]
    etichetta01 = (etichetta == valori[1]).astype(int)  # es. donna -> 0, uomo -> 1
    if np.mean(cluster == etichetta01) < 0.5:
        cluster = 1 - cluster
    return np.mean(cluster == etichetta01), valori[cluster]


def livello_caso(cluster, etichetta):
    """Quota ottenibile per caso: 95° percentile su 200 mescolamenti dell'etichetta."""
    rng = np.random.default_rng(0)
    return np.percentile([abbina(cluster, rng.permutation(etichetta))[0] for _ in range(200)], 95)


def analizza(X_volti, X_voci, etichetta):
    """K-means su volti, voci e combinato; tabella di quote e livelli del caso (anche volti contro voci)."""
    spazi = {"Volti": X_volti, "Voci": X_voci, "Combinato": combina(X_volti, X_voci)}
    cluster = {nome: kmeans(X) for nome, X in spazi.items()}

    tabella = pd.DataFrame(columns=["quota", "caso"], dtype=float)
    for nome in spazi:
        tabella.loc[nome] = [abbina(cluster[nome], etichetta)[0], livello_caso(cluster[nome], etichetta)]
    tabella.loc["Volti ↔ voci"] = [abbina(cluster["Voci"], cluster["Volti"])[0],
                                   livello_caso(cluster["Voci"], cluster["Volti"])]
    return spazi, cluster, tabella


def tre_nuvole(prefisso, titolo, spazi, cluster, etichetta, punti, colori=COLORI_CLASSI):
    """Tre immagini con gli stessi punti (PCA a 2): dati grigi, gruppi del k-means con centri, etichetta vera."""
    sottotitoli = ["i dati come li vede il k-means", "i 2 gruppi del k-means e i loro centri (X)",
                   "i gruppi corrispondono all'etichetta vera?"]
    for passo, sottotitolo in enumerate(sottotitoli, start=1):
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        for a, nome in zip(ax, spazi):
            Z = PCA(2).fit_transform(spazi[nome])               # 2 dimensioni solo per disegnare
            quota, gruppi = abbina(cluster[nome], etichetta)
            if passo == 1:
                a.scatter(Z[punti, 0], Z[punti, 1], c="gray", s=10, alpha=0.6)
                a.set_title(f"{nome}: i dati, senza etichette")
            else:
                colore_da = gruppi if passo == 2 else etichetta    # passo 2: k-means; passo 3: verità
                for i, (classe, colore) in enumerate(zip(np.unique(etichetta), colori)):
                    scelti = punti[colore_da[punti] == classe]
                    nome_legenda = f"gruppo {i + 1}" if passo == 2 else classe
                    a.scatter(Z[scelti, 0], Z[scelti, 1], c=colore, s=10, alpha=0.6, label=nome_legenda)
                    if passo == 2:                                 # centro = media del gruppo
                        centro = Z[gruppi == classe].mean(axis=0)
                        a.scatter(centro[0], centro[1], c="black", marker="X", s=200, edgecolor="white", lw=1.5)
                a.set_title(f"{nome}: i {K} gruppi del k-means" if passo == 2
                            else f"{nome}: etichetta vera ({quota:.0%} in accordo)")
            a.set(xticks=[], yticks=[], xlabel="PC1", ylabel="PC2")
        if passo > 1:
            ax[0].legend(markerscale=2, loc="lower left")
        fig.suptitle(f"{titolo}: {sottotitolo}")
        salva(fig, f"{prefisso}_{passo}.png")


# =============================================================================
# 4. GRAFICO 1: DA VOLTO E VOCE A NUMERI (prima clip neutra)
# =============================================================================
esempio = [nome for nome in nomi if "_NEU_" in nome][0]
gray, (x, y, w, h) = trova_volto(DATI / "VideoFlash" / f"{esempio}.flv")
volto = ritaglia_volto(gray, (x, y, w, h))
_, disegno_hog = hog_volto(volto, disegno=True)
audio, sr = carica_audio(DATI / "AudioWAV" / f"{esempio}.wav")
spettro = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
f0, _ = pitch_parlato(audio, sr)

# quattro pannelli: fotogramma con il volto, ritaglio, HOG, spettrogramma della voce con il pitch
fig, ax = plt.subplots(1, 4, figsize=(18, 4.5), gridspec_kw={"width_ratios": [1.3, 1, 1, 2]})
ax[0].imshow(gray, cmap="gray")
ax[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="tab:green", lw=2.5))
ax[0].set_title("1. Fotogramma (vicino al centro)\n+ volto trovato (Haar)")
ax[1].imshow(volto, cmap="gray")
ax[1].set_title("2. Ritaglio 64x64\nequalizzato")
ax[2].imshow(disegno_hog, cmap="gray")
ax[2].set_title("3. HOG: orientazione\ndei gradienti")
for i in range(3):
    ax[i].axis("off")
ax[3].imshow(spettro, origin="lower", aspect="auto", cmap="gray_r", extent=[0, len(audio) / sr, 0, sr / 2])
ax[3].plot(librosa.times_like(f0, sr=sr), f0, color="tab:purple", lw=3, label="pitch")
ax[3].set(ylim=(0, 1000), xlabel="tempo (s)", ylabel="frequenza (Hz)",
          title="4. Voce: spettrogramma + pitch (→ MFCC, pitch, energia)")
ax[3].legend(loc="upper right")
fig.suptitle(f"Da volto e voce a numeri (clip {esempio})")
salva(fig, "1_pipeline.png")


# =============================================================================
# 5. GENERE (una riga per attore: media delle sue clip neutre)
# =============================================================================
neutre = (info["emozione"] == "NEU").values
attori = np.sort(info.loc[neutre, "attore"].unique())
sesso = sesso_attore.loc[attori].values


def media_per_attore(matrice):
    """Una riga per attore: la media delle sue clip neutre."""
    return pd.DataFrame(matrice[neutre]).groupby(info.loc[neutre, "attore"].values).mean().to_numpy()


voci_A = media_per_attore(voci)

# GRAFICO 2: k-means sul solo pitch; istogramma per sesso, centri (tratteggio) e confine (punti)
pitch = voci_A[:, [24]]
km_pitch = KMeans(n_clusters=K, n_init=30, random_state=0).fit(pitch)
centri = np.sort(km_pitch.cluster_centers_[:, 0])
confine = centri.mean()
quota_pitch = abbina(km_pitch.labels_, sesso)[0]

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist([2 ** pitch[sesso == "donna", 0], 2 ** pitch[sesso == "uomo", 0]],   # da ottave a Hz
        bins=25, stacked=True, color=COLORI_GENERE, label=["donna", "uomo"])
for centro in centri:
    ax.axvline(2 ** centro, color="black", ls="--", lw=1.5)
ax.axvline(2 ** confine, color="black", ls=":", lw=2)
ax.text(2 ** confine, ax.get_ylim()[1] * 0.95, " confine", va="top")
ax.set(xlabel="pitch mediano dell'attore (Hz)", ylabel="numero di attori",
       title=f"K-means sul solo pitch: centri (tratteggio) e confine (punti) - {quota_pitch:.0%} in accordo col sesso")
ax.legend()
salva(fig, "2_pitch_kmeans.png")

# GRAFICO 3: k-means su volti, voci e combinato, mostrato in tre passi
spazi_A, cluster_A, tab_A = analizza(prepara_volti(media_per_attore(hogs)), prepara_voci(voci_A), sesso)
tre_nuvole("3_genere", "Genere", spazi_A, cluster_A, sesso, punti=np.arange(len(sesso)),
           colori=COLORI_GENERE)


# =============================================================================
# 6. EMOZIONI: ALTA O BASSA ATTIVAZIONE (una riga per clip, normalizzata rispetto al proprio attore)
#    k-means con 2 gruppi
# =============================================================================
scelte = info["emozione"].isin(EMOZIONI).values         # solo le 5 emozioni: il disgusto resta fuori
attore = info.loc[scelte, "attore"].values
emozione = info.loc[scelte, "emozione"].values
intensita = info.loc[scelte, "intensita"].values
# etichetta vera a 2 valori: il k-means non la vede, serve solo a valutare i suoi 2 gruppi
attivazione = np.where(np.isin(emozione, EMOZIONI_ALTE), "alta attivazione", "bassa attivazione")


def normalizza_per_attore(matrice):
    """Per ogni attore: (valore - sua media) / sua deviazione standard, così resta l'emozione e non la persona."""
    X = pd.DataFrame(matrice[scelte])
    per_attore = X.groupby(attore)
    return ((X - per_attore.transform("mean")) / (per_attore.transform("std", ddof=0) + 1e-6)).to_numpy()


spazi_B, cluster_B, tab_B = analizza(prepara_volti(normalizza_per_attore(hogs)),
                                     prepara_voci(normalizza_per_attore(voci)), attivazione)

# GRAFICO 4: come il 3, disegnando 1500 clip a caso
mille_cinquecento = np.sort(np.random.default_rng(0).choice(len(attivazione), 1500, replace=False))
tre_nuvole("4_attivazione", "Emozioni - attivazione (1500 clip a caso)", spazi_B, cluster_B, attivazione,
           punti=mille_cinquecento)

# per ogni spazio: quali clip il k-means ha messo nel cluster «alta attivazione»
in_alta = {nome: abbina(cluster_B[nome], attivazione)[1] == "alta attivazione" for nome in cluster_B}

# GRAFICO 5: per ogni emozione, quota di clip nel cluster «alta attivazione» (una barra per spazio).
# come si distribuisce ciascuna emozione tra i due.
fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(len(EMOZIONI))
for i, nome in enumerate(in_alta):
    quote = [np.mean(in_alta[nome][emozione == e]) for e in EMOZIONI]
    ax.bar(x + (i - 1) * 0.27, quote, 0.27, color=COLORI_SPAZI[nome], label=nome,
           edgecolor="white", linewidth=2)                      # barre staccate: niente bande di Mach
ax.axvline(2.5, color="gray", lw=1.5)
ax.text(1, 1.07, "attese in alto", ha="center", fontsize=13)
ax.text(3.5, 1.07, "attese in basso", ha="center", fontsize=13)
ax.set(xticks=x, xticklabels=[f"{NOMI_EMOZIONI[e]}\n(n={np.sum(emozione == e)})" for e in EMOZIONI],
       ylim=(0, 1.15), ylabel="quota nel cluster «alta attivazione»",
       title="Emozione per emozione, chi finisce nel cluster «alta attivazione»?")
ax.legend(loc="center right", fontsize=10)
salva(fig, "5_emozioni.png")

# GRAFICO 6: la stessa quota al crescere dell'intensità recitata (frase IEO), voci e volti
stili = {"ANG": ("tab:red", "o-"), "HAP": ("gold", "s-"), "FEA": ("tab:purple", "^-"), "SAD": ("tab:blue", "D-")}
fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for a, nome in zip(ax, ["Voci", "Volti"]):
    for e, (colore, stile) in stili.items():
        quote = [np.mean(in_alta[nome][(emozione == e) & (intensita == livello)]) for livello in ["LO", "MD", "HI"]]
        a.plot([0, 1, 2], quote, stile, color=colore, lw=2, ms=9, label=NOMI_EMOZIONI[e])
    a.set(xticks=[0, 1, 2], xticklabels=["bassa", "media", "alta"], ylim=(-0.03, 1.03),
          xlabel="intensità con cui l'attore recita (frase IEO)")
    a.set_title(nome, fontweight="bold")
    a.grid(axis="y", color="lightgray", lw=0.8)
ax[0].set_ylabel("quota nel cluster «alta attivazione»")
ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle("Il cluster delle voci segue l'intensità recitata (circa 91 clip per punto)")
salva(fig, "6_intensita.png")


# =============================================================================
# 7. GRAFICO 7: RIEPILOGO (quote in accordo e livello del caso, trattino nero)
# =============================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for a, tab, titolo in [(ax[0], tab_A, "Genere (attori)"), (ax[1], tab_B, "Emozioni (clip)")]:
    x = np.arange(len(tab))
    a.bar(x, tab["quota"], color=list(COLORI_SPAZI.values()) + [COLORE_VOLTI_VOCI], width=0.6)
    a.hlines(tab["caso"], x - 0.35, x + 0.35, color="black", lw=2.5, label="livello del caso")
    for xi, quota, caso in zip(x, tab["quota"], tab["caso"]):
        a.text(xi, max(quota, caso) + 0.02, f"{quota:.0%}", ha="center", va="bottom")
    a.set(title=titolo, ylim=(0, 1.1), xticks=x, xticklabels=tab.index)
ax[0].set_ylabel("quota di elementi in accordo")
ax[1].legend(loc="upper right")
fig.suptitle("Volti, voci, combinato: cluster contro etichetta vera   |   Arancione: cluster dei volti contro quelli delle voci")
salva(fig, "7_riepilogo.png")

print("Fatto.")
