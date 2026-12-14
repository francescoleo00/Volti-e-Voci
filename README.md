# Volti-e-Voci

Progetto svolto da:

Francesco Leo (48136A),
Ilary Di Ruggieri (62605A),
Federico Trane (65849A).

# Di cosa tratta

Progetto per l'esame di **Modelli della percezione / Visualizzazione scientifica**. Senza usare etichette, il k-means (k = 2) divide le clip
del dataset **CREMA-D** in due gruppi. Il progetto verifica se questi gruppi coincidono con due categorie reali:

- **Genere**: uomo o donna, con una riga per attore (media delle sue clip neutre).
- **Emozioni**: alta attivazione (rabbia, gioia, paura) o bassa attivazione (neutro, tristezza), con una riga
  per clip, normalizzata rispetto al proprio attore.

## Dataset

Il progetto usa **CREMA-D**: attori che recitano brevi frasi in inglese esprimendo emozioni diverse.
Ogni clip ha sia il video del volto sia l'audio della voce.

- **91 attori** (48 uomini e 43 donne) tra i 20 e i 74 anni, di diverse etnie.
- **12 frasi**, ciascuna recitata con **6 emozioni**: rabbia (ANG), disgusto (DIS), paura (FEA),
  gioia (HAP), neutro (NEU) e tristezza (SAD).
- **Intensità**: la frase "It's eleven o'clock" (IEO) è recitata a tre livelli (bassa, media, alta);
  per le altre frasi il livello non è specificato.
- I **nomi dei file** contengono quasi tutte le informazioni:
  `attore_frase_emozione_intensità`, per esempio `1001_DFA_ANG_XX`.

Dal dataset lo script usa:
- `AudioWAV/`: l'audio delle clip (.wav), da cui si ricavano MFCC, pitch ed energia;
- `VideoFlash/`: i video (.flv), da cui si ricava il volto;
- `VideoDemographics.csv`: usato come etichetta vera per il genere.

In totale lo script lavora su **7441 clip**. Il disgusto è escluso dall'analisi delle emozioni,
quindi in quella parte restano le altre 5 emozioni.

Il dataset non è incluso nel repository (circa 3 GB): va scaricato dalla pagina ufficiale
e copiato in `Script/CREMA-D/`.

I risultati sono mostrati nella presentazione.

##

**Come abbiamo usato l'AI**: per aiutarci nella scrittura del codice Python. Non è stato utilizzato per l'analisi critica dei risultati e decisioni sulle scelte progettuali.
