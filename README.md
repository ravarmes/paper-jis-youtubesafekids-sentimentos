# Can Caregivers Trust the Score? — code and data

Code and data behind the article *Can Caregivers Trust the Score? Auditing the Signals of a
Sentiment-Based Re-ranker for Children's Video Search* (submitted to the Journal on
Interactive Systems).

> **Content warning.** The corpus contains profanity, insults, sexual references and other offensive language, transcribed
> from adult animation. It is published for research on child safety only. Do not show it to children, and do not use its
> sentences outside a research context.

> Public repository: <https://github.com/ravarmes/paper-jis-youtubesafekids-sentimentos>.
> Mirrored from a private monorepo; pull requests are not accepted here.

The article audits the three readings that the YouTube Safe Kids prototype shows a caregiver
for each search result — the position (Safety Score), the colour (predicted sentiment class)
and the percentage (predicted suitability) — and a fourth reading it proposes, a "check this"
flag. It does not propose a new classifier: it retrains the deployed one with its original
recipe and measures generalisation to unseen videos and series, whose content gets demoted,
calibration, deferral to the caregiver and robustness to caption-like input.

## How to run

Python 3.9+, with `torch` (CUDA recommended), `transformers`, `scikit-learn`, `scipy`,
`numpy` and `matplotlib`. BERTimbau (`neuralmind/bert-base-portuguese-cased`) is read from
the local Hugging Face cache; download it once beforehand.

```bash
cd experimentos
# tables and figures, from the saved predictions (seconds, no GPU)
python fontes.py
python analise_generalizacao.py && python analise_calibracao.py && python analise_deferencia.py
python analise_robustez.py && python analise_amostragem.py && python analise_sementes.py
python analise_prototipo.py && python figura_interface.py && python gerar_numeros.py
```

[`experimentos/README.md`](experimentos/README.md) describes each script: what it reads, what it writes, how long it takes and
which table or figure of the article it produces, including the three training protocols.

The three training protocols are the only expensive steps. Their predictions (`logits_*.npz`) are
versioned in `resultados/`, so every analysis can be re-run without retraining.

## Structure

| Path | Content |
|---|---|
| `dados/corpus.csv` | 2,654 sentences, each with the final label (`AS`), the label before the blind review (`AS_ANTERIOR`), video code, video title and narrative position |
| `dados/reanotacao.csv` | blind review of the labels: 636 sentences, the reason each was included (`TRIAGEM`, `CONTROLE`, `NEG_INFANTIL`), the previous label and the three votes (`R1`–`R3`, `DESEMPATE`) |
| `dados/corpus-rubrica*.md` | annotation guidelines (Portuguese and English) |
| `experimentos/treino.py` | training recipe of the deployed classifier, unchanged |
| `experimentos/fontes.py` | explicit rules that assign franchise and content category |
| `experimentos/protocolo_*.py` | the three evaluation protocols (R, G and S) |
| `experimentos/prototipo.py`, `infere_textos.py` | what the released prototype reads, and its predictions |
| `experimentos/analise_*.py` | one script per research question |
| `experimentos/metricas.py` | definitions of every metric (ECE, Brier, AUROC, AURC, cluster bootstrap) |
| `experimentos/gerar_numeros.py` | JSON results → LaTeX macros and tables |
| `resultados/` | logits, JSON results and `fontes_videos.csv` (category of every title, for audit) |

## Data

The corpus is the one used to train YouTube Safe Kids, after a blind review of some of its
labels. Its 2,654 sentences were transcribed from YouTube videos with the support of
transcription tools (Clipto and NotebookLM); each row carries a video code (`VIDEO`), the video
title and the position in the narrative (`PARTE`).

The labels are human. In the original annotation, four annotators labelled every sentence by
hand following `dados/corpus-rubrica.md`, and the final label was their majority vote, with
ties settled by the professor among them. Their individual votes are not part of this file.
In the blind review (Section 4.1 of the paper), three annotators labelled 636 sentences again,
seeing only the sentence, and the new label is the majority of their votes. `AS` holds the
current label and `AS_ANTERIOR` the label before the review; `dados/reanotacao.csv` has the
votes, and `experimentos/analise_reanotacao.py` measures the agreement on the random control
sample. The sentences flagged for review were selected with the help of a generative AI
model, used only to choose them. Ninety-five entries that did not reproduce the speech of their
video were removed in the same revision. The classifier is trained and evaluated on these
labels, and none of its predictions is stored in the corpus. A video can appear under more than one title (compilations split into numbered parts), so the
by-video partition groups sentences by `VIDEO`; `fontes.py` checks that every title belongs to a
single video.

**Known issue.** The code `v093` covers two videos from different series, South Park (11 sentences) and Rick and Morty
(8 sentences), because one sentence was recorded with the identifier of the other video. In the by-video partition the two
videos always fall in the same fold, so no sentence of either leaks between training and test. The by-series partition uses
the title and is not affected. We kept the code so that the published partitions can be reproduced.

## How to cite

See `CITATION.cff`.

## Licence

Code under MIT. The annotation (final label, label before the blind review, votes of the blind
review, guidelines) under CC BY 4.0. The transcribed sentences are short excerpts of third-party videos, reproduced as
quotation for research purposes; no licence over them is granted. See `LICENSE`.
