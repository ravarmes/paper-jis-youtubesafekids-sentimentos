"""O prototipo como foi publicado, o prototipo como foi projetado e a legenda automatica real.

Le logits_prototipo.npz (infere_textos.py) e responde, sempre com modelos que nao viram o
video (esquemas por video e por serie, media de cinco sementes):

  1. CONFIGURACAO  nas mesmas frases, quanto muda ao trocar 64 tokens sem marcacao de negacao
                   (avaliada) por 128 tokens com marcacao (prototipo)?
  2. ENTRADA       a decisao de rebaixar o video a partir do texto que o prototipo le concorda
                   com a regra aplicada aos rotulos humanos de todas as frases do video? As
                   variantes separam o efeito do titulo, das tres frases, da marcacao de negacao
                   e do limite de tokens. Nos videos com descricao coletada, compara-se o
                   prototipo publicado (titulo + descricao) com o projetado (mais as frases), e
                   mede-se em quantos a descricao empurra as frases para fora do limite.
  3. LEGENDA REAL  nas frases alinhadas com a legenda automatica do YouTube, quanto mudam a
                   classe, o rebaixamento e a calibracao em relacao a frase do corpus?

Nao ha rotulo humano para o bloco de texto, so para as frases: a referencia do item 2 e a
decisao que a regra do sistema tomaria com rotulos perfeitos de todas as frases anotadas.

Saida: resultados/prototipo.json
"""

from __future__ import annotations

import json

import numpy as np

import metricas as M
from analise_sementes import med
from caminhos import RESULTADOS, prepara_saidas

CATEGORIAS = ["adulta", "classica", "narrativa", "educativa"]
VIDEO = ["titulo", "titulo_frases", "titulo_frases_neg0", "titulo_frases_64", "frases3", "publicado", "projetado", "projetado_asr"]


def resume(lista):
    return {k: med([x[k] for x in lista]) for k in lista[0] if lista[0][k] is not None}


def main() -> None:
    prepara_saidas()
    d = np.load(RESULTADOS / "logits_prototipo.npz", allow_pickle=True)
    g = np.load(RESULTADOS / "logits_agrupado.npz", allow_pickle=True)
    y, gv, cat = g["rotulos"], g["grupo_video"], g["categoria"]
    oh = np.eye(3)[y]
    runs = {e: [k.split("__")[1] for k in d.files if k.startswith(f"frase_ref__{e}_s")] for e in ("video", "serie")}
    nomes = [k[: -len("__chave")] for k in d.files if k.endswith("__chave")]
    # regra do sistema sobre os rotulos: rebaixa se Negativo supera as outras duas
    vids = {v: np.where(gv == v)[0] for v in np.unique(gv)}
    orac = {v: bool(oh[i].mean(0)[0] > max(oh[i].mean(0)[1:])) for v, i in vids.items()}
    cv = {v: str(cat[i][0]) for v, i in vids.items()}
    res = {"tokens": {n: {"mediana": float(np.median(d[f"{n}__ntokens"])), "acima_128": float((d[f"{n}__ntokens"] > 128).mean()),
                          "acima_64": float((d[f"{n}__ntokens"] > 64).mean()), "n": int(len(d[f"{n}__ntokens"]))} for n in nomes}}
    if "projetado__antes" in d.files:
        antes, total = d["projetado__antes"], d["projetado__ntokens"]
        corte = antes >= 128
        rebaixa = np.array([orac[str(v)] for v in d["projetado__chave"]])
        res["truncamento"] = {"n": int(len(antes)), "perde_todas": int(corte.sum()),
                              "perde_parte": int(((antes < 128) & (total > 128)).sum()),
                              "perde_todas_oraculo": int((corte & rebaixa).sum())}

    res["config"], res["entrada"], res["legenda"] = {}, {}, {}
    for e, rs in runs.items():
        if not rs:
            continue
        # 1. configuracao
        L = []
        for r in rs:
            a, b = d[f"frase_ref__{r}"].astype(float), d[f"frase_proto__{r}"].astype(float)
            pa, pb = a.argmax(1), b.argmax(1)
            L.append({"f1_ref": M.f1_macro(y, pa), "f1_proto": M.f1_macro(y, pb), "dif_f1": M.f1_macro(y, pa) - M.f1_macro(y, pb),
                      "muda_classe": float((pa != pb).mean()), "muda_rebaixa": float(((pa == 0) != (pb == 0)).mean()),
                      "recall_ref": M.por_classe(y, pa)["neg"]["recall"], "recall_proto": M.por_classe(y, pb)["neg"]["recall"],
                      "ece_ref": M.ece_topo(M.softmax(a), y), "ece_proto": M.ece_topo(M.softmax(b), y)})
        res["config"][e] = resume(L)

        # 2. entrada
        bl = {}
        todas = {r: {v: M.softmax(d[f"frase_ref__{r}"][i].astype(float)).mean(0) for v, i in vids.items()} for r in rs}

        def avalia(dec: dict, p: dict) -> dict:
            vs = list(dec)
            o = np.array([orac[v] for v in vs])
            m = np.array([dec[v] for v in vs])
            c = np.array([cv[v] for v in vs])
            inf = np.isin(c, ["narrativa", "educativa"])
            alt = np.array([p[v].max() for v in vs])
            return {"n": len(vs), "n_oraculo": int(o.sum()), "concorda": float((m == o).mean()), "n_concorda": int((m == o).sum()),
                    "perdidos": int((o & ~m).sum()), "indevidos": int((m & ~o).sum()), "rebaixados": int(m.sum()),
                    "recall": float(m[o].mean()) if o.any() else np.nan, "inf_indevidos": int((m & ~o & inf).sum()),
                    "adulta_perdidos": int((o & ~m & (c == "adulta")).sum()), "conf_media": float(alt.mean())}

        chaves_video = [n for n in VIDEO if n in nomes]
        for n in chaves_video:
            ch = [str(v) for v in d[f"{n}__chave"]]
            L, R = [], []
            for r in rs:
                p = dict(zip(ch, M.softmax(d[f"{n}__{r}"].astype(float))))
                L.append(avalia({v: bool(q.argmax() == 0) for v, q in p.items()}, p))
                R.append(avalia({v: bool(todas[r][v].argmax() == 0) for v in ch}, {v: todas[r][v] for v in ch}))
            bl[n] = {"bloco": resume(L), "media_das_frases": resume(R),
                     "categorias": {c: sum(cv[v] == c for v in ch) for c in CATEGORIAS}}
            print(f"{e:6s} {n:20s} n={len(ch):3d} oraculo rebaixa {L[0]['n_oraculo']:3d} | concorda {bl[n]['bloco']['concorda']['media']:.3f}"
                  f" (frases {bl[n]['media_das_frases']['concorda']['media']:.3f}) perdidos {bl[n]['bloco']['perdidos']['media']:.1f}"
                  f" indevidos {bl[n]['bloco']['indevidos']['media']:.1f} infantis indevidos {bl[n]['bloco']['inf_indevidos']['media']:.1f}")
        res["entrada"][e] = bl

        # 3. legenda real
        if "asr" in nomes:
            k = d["asr__chave"].astype(int)
            yy, wer = y[k], d["asr__wer"]
            L = []
            for r in rs:
                z = d[f"frase_ref__{r}"].astype(float)
                t = M.ajusta_temperatura(z, y)
                a, b = z[k], d[f"asr__{r}"].astype(float)
                pa, pb = a.argmax(1), b.argmax(1)
                L.append({"f1_corpus": M.f1_macro(yy, pa), "f1_asr": M.f1_macro(yy, pb), "ac_corpus": float((pa == yy).mean()),
                          "ac_asr": float((pb == yy).mean()), "muda_classe": float((pa != pb).mean()),
                          "muda_rebaixa": float(((pa == 0) != (pb == 0)).mean()), "novos": int(((pb == 0) & (pa != 0)).sum()),
                          "perdidos": int(((pb != 0) & (pa == 0)).sum()),
                          "recall_corpus": float((pa[yy == 0] == 0).mean()) if (yy == 0).any() else None,
                          "recall_asr": float((pb[yy == 0] == 0).mean()) if (yy == 0).any() else None,
                          "conf_corpus": float(M.softmax(a).max(1).mean()), "conf_asr": float(M.softmax(b).max(1).mean()),
                          "ece_corpus": M.ece_topo(M.softmax(a, t), yy), "ece_asr": M.ece_topo(M.softmax(b, t), yy)})
            res["legenda"][e] = {"n": int(len(k)), "n_videos": int(len(set(gv[k]))), "wer_medio": float(wer.mean()),
                                 "wer_mediana": float(np.median(wer)), "sem_erro": float((wer == 0).mean()),
                                 "rotulos": np.bincount(yy, minlength=3).tolist(), **resume(L)}
    with open(RESULTADOS / "prototipo.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
