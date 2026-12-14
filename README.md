# Volti-e-Voci

Lavoro svolto da:

Francesco Leo (48136A),
Ilary Di Ruggieri (62605A),
Federico Trane (65849A).

# Di cosa tratta

Progetto per l'esame di **Modelli della percezione / Visualizzazione scientifica**. Senza usare etichette, il k-means (k = 2) divide le clip
del dataset CREMA-D in due gruppi. Il progetto verifica se questi gruppi coincidono con due categorie reali:

- **Genere**: uomo o donna, con una riga per attore (media delle sue clip neutre).
- **Emozioni**: alta attivazione (rabbia, gioia, paura) o bassa attivazione (neutro, tristezza), con una riga
  per clip, normalizzata rispetto al proprio attore.

## Feature
- **Volti**: si sceglie il fotogramma più vicino al centro del video in cui c'è un volto (rilevatore di Haar).
  Il volto viene ritagliato a 64×64 ed equalizzato, poi se ne calcola l'HOG, ridotto con la PCA a 50 dimensioni.
- **Voci**: media e deviazione standard degli MFCC 1-12, pitch (YIN) ed energia. Il pitch ha peso triplo.
- **Combinato**: volti e voci affiancati, con lo stesso peso.

## Risultati
| Spazio      | Genere | Emozioni |
|-------------|:------:|:--------:|
| Volti       |  58%   |   62%    |
| Voci        |  96%   |   74%    |
| Combinato   |  97%   |   76%    |

Le percentuali indicano quanta parte dei gruppi del k-means è in accordo con l'etichetta vera.
Ogni valore è confrontato con un livello del caso, stimato con 200 permutazioni delle etichette.
In sintesi, la voce separa quasi perfettamente il genere e coglie bene l'attivazione emotiva,
mentre il volto (descritto con l'HOG) resta vicino al caso.

## Esecuzione
1. Scaricare [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) e mettere `AudioWAV/`,
   `VideoFlash/` e `VideoDemographics.csv` in `Script/CREMA-D/`.
2. Installare le dipendenze:
   `pip install librosa "opencv-python<5" scikit-learn scikit-image joblib pandas matplotlib`
3. Lanciare `python Script/Volti_Voci.py`. I grafici vengono salvati in `Script/risultati/`.
