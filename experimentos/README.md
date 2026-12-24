# Experiments: one section per script

Every number, table and figure of the article comes from these scripts. Training needs a GPU; every analysis
runs in seconds from the predictions saved in `../resultados/`. Run the scripts from this folder.

**To regenerate all tables and figures without training:**

```bash
python fontes.py && python analise_reanotacao.py
python analise_generalizacao.py && python analise_calibracao.py && python analise_deferencia.py
python analise_robustez.py && python analise_amostragem.py && python analise_sementes.py
python analise_prototipo.py && python figura_interface.py && python gerar_numeros.py
```

| Step | Scripts | GPU |
|---|---|---|
| 1. Describe the corpus | `fontes.py` | no |
| 2. Train | `protocolo_referencia.py`, `protocolo_agrupado.py`, `protocolo_sementes.py` | yes |
| 3. Collect and score what the prototype reads | `coleta_youtube.py`, `alinha_legendas.py`, `infere_textos.py` | only the last |
| 4. Analyse | `analise_*.py` | no |
| 5. Write the article's numbers and figures | `figura_interface.py`, `gerar_numeros.py` | no |

## Corpus

### `fontes.py`
Assigns a franchise and a content category to each video, from explicit rules over the title. A title that matches no
rule stops the script.
- **Reads:** `../dados/corpus.csv`
- **Writes:** `../resultados/fontes_videos.csv`, `../resultados/corpus_resumo.json`
- **In the article:** Section 4.1, Table 1

### `analise_reanotacao.py`
Agreement in the blind review of the labels. Three annotators labelled 636 sentences again, seeing only the sentence: sentences
flagged because their label seemed to contradict the rubric, a random control sample of up to 75 sentences per category and all
Negative sentences of children's content. Agreement (Fleiss' and Cohen's kappa) is measured only on the control sample, with
intervals that resample sentences within each category. The script also counts how many labels the review changed in each group.
- **Reads:** `../dados/reanotacao.csv` (the votes are read from the returned spreadsheets, which are not distributed)
- **Writes:** `../resultados/reanotacao.json`
- **In the article:** Section 4.1

## Training

### `treino.py`
The training recipe of the classifier (BERTimbau, 5 epochs, batch 8, learning rate 3e-5) and the loading of the
corpus. A library used by the protocols, not a script to run.

### `protocolo_referencia.py` (Protocol R)
Retrains the five-model ensemble on the reference partition and scores the held-out sentences, clean and degraded.
- **Writes:** `../resultados/logits_referencia.npz`
- **Time:** about 10 minutes on an RTX 4050 laptop GPU
- **In the article:** Section 4.2; input of RQ3, RQ4 and RQ5

### `protocolo_agrupado.py` (Protocol G)
Five-fold cross-validation by sentence, by video and by series.
- **Writes:** `../resultados/logits_agrupado.npz`
- **Time:** about 35 minutes
- **In the article:** Section 4.3; input of RQ1 to RQ4

### `protocolo_sementes.py` (Protocol S)
Repeats Protocols R and G with other training and partition seeds, with training sets of equal size, and with an
oversampling balanced by audience. Each training run is saved separately, so the script can be stopped and resumed. To stop it
after the current run, create an empty file named `PARAR` in `dados-completos/sementes/`.
- **Writes:** partial files and model weights outside this repository (`dados-completos/`, not distributed)
- **Options:** `--blocos base pareado publico referencia` selects what to run; `--max N` stops after N runs
- **Time:** 235 training runs; 9 to 16 hours
- **In the article:** Section 4.4

### `confere_reproducao.py`
Optional. Compares the retrained ensemble with the predictions of the original run. Needs a file that is not
distributed; its result is in `../resultados/reproducao.json`.

## What the prototype reads

### `prototipo.py`
The text preparation of the released prototype, reproduced function by function: how the block is assembled, how
negation is marked and how three sentences are taken from a caption. A library.

### `coleta_youtube.py`
Collects the title, the description and the Portuguese captions of the videos. It downloads no video or audio, pauses between
requests and stops at the first refusal of the platform. It needs the video identifiers, which are not part of this repository.
- **Options:** `--api` collects the descriptions through the YouTube Data API (key in the variable `YOUTUBE_API_KEY`);
  without it, the script collects captions, one video at a time
- **Writes:** `dados-completos/youtube/` (third-party text, not distributed)

### `alinha_legendas.py`
Finds, in the automatic caption of each video, the passage that corresponds to each annotated sentence. It also counts how many
words of each sentence the caption keeps, separating the profanities of a fixed list (`PALAVROES`) from the other words.
- **Writes:** `dados-completos/legendas-alinhadas.json` (not distributed) and `../resultados/legendas_resumo.json` (counts only)
- **In the article:** Sections 4.5 and 5.5.5

### `infere_textos.py`
Scores the text blocks of the prototype and the recognised sentences with models that did not see the video. A video code whose
sentences belong to two series joins two videos and has no single block, so it is left out of the sets of videos (one code in this corpus).
- **Writes:** `../resultados/logits_prototipo.npz` (predictions only, by video code)
- **Time:** about two minutes on a GPU, after `protocolo_sementes.py`, whose weights it reads
- **In the article:** Sections 4.5 and 5.5.6

## Analysis

### `metricas.py`
Definitions of every measure: F1, boundary errors, ECE, Brier score, temperature scaling, AUROC, risk--coverage and the bootstrap
by video or series. A library.

### `analise_generalizacao.py`
Performance on unseen videos and series, and what is demoted by content category.
- **Writes:** `../resultados/generalizacao.json`
- **In the article:** RQ1 and RQ2, Tables 2 and 3

### `analise_calibracao.py`
Calibration of the confidence and of the percentage, before and after temperature scaling.
- **Writes:** `../resultados/calibracao.json` and the reliability figure
- **In the article:** RQ3, Table 4, Figure 4

### `analise_deferencia.py`
Which uncertainty signal finds more of the wrong demotion decisions.
- **Writes:** `../resultados/deferencia.json` and the risk--coverage figure
- **In the article:** RQ4, Table 5, Figure 5

### `analise_robustez.py`
Effect of the caption format and of synthetic noise on the ensemble.
- **Writes:** `../resultados/robustez.json`
- **In the article:** RQ5, Table 6

### `analise_amostragem.py`
How often three sentences lead to a different decision than all the sentences of a video, and how many of the items that are not
demoted are labelled Negative.
- **Writes:** `../resultados/amostragem.json`
- **In the article:** Section 4.5

### `analise_sementes.py`
Variation between seeds, the control for training size, degraded text on unseen videos and series, and the balance by audience.
It also reads the duration of each training run from the log of `protocolo_sementes.py`, when the log is present.
- **Writes:** `../resultados/logits_sementes.npz` (from the partial files, if present) and `../resultados/sementes.json`
- **In the article:** Sections 4.7, 5.1, 5.2, 5.5 and 6.4; Table 3

### `analise_prototipo.py`
The released prototype, the prototype as designed, and real automatic captions.
- **Writes:** `../resultados/prototipo.json`
- **In the article:** Sections 5.5.5 and 5.5.6; Table 8

## Output of the article

### `figura_interface.py`
Draws the interface cards with real predictions. The videos are chosen by a rule documented in the script.
- **In the article:** Figures 3 and 6

### `gerar_numeros.py`
Turns the JSON results into the LaTeX macros and tables of the article, in English and Portuguese. Outside the monorepo of the
article, it writes to `../saidas/`. It also reads `../resultados/versao-submetida/generalizacao.json`, the generalisation results of
the submitted version (labels before the blind review), which the article compares with the current ones. That file is not
regenerated: it is kept as it was produced for the submission.

### `caminhos.py`
The folders used by every script. A library.
