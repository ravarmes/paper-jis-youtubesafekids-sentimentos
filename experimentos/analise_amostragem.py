"""Duas perguntas sobre o que escapa ao responsavel, sem treino novo.

1. TRES TRECHOS BASTAM?
   O sistema le tres trechos de cada video. Com as predicoes por frase ja salvas
   (logits_agrupado.npz, modelo que nao viu o video), sorteiam-se tres frases de cada
   video com MIN_FRASES ou mais, uma de cada parte da narrativa quando o video tem inicio,
   meio e fim, e recalcula-se a decisao de rebaixar (media das probabilidades). A taxa de
   mudanca em relacao a decisao com todas as frases do video mede a instabilidade que vem
   so da amostragem. O mesmo sorteio sobre os ROTULOS mede a parte que nao depende do
   modelo. Limite: as frases do corpus ja sao uma amostra do video; o que se mede e a
   amostragem dentro dela, nao a cobertura do video inteiro.

2. O QUE SIGNIFICA NAO SER REBAIXADO?
   Entre as frases que o modelo NAO prediz Negativo, quantas tem rotulo Negativo (taxa de
   omissao falsa)? E a chance de uma cor amarela ou verde estar sobre conteudo que o
   rotulo chama de Negativo. Por categoria de conteudo e por cor, com IC por grupo.

Saida: resultados/amostragem.json
"""

from __future__ import annotations

import csv
import json

import numpy as np

import metricas as M
from caminhos import CORPUS, RESULTADOS, prepara_saidas

MIN_FRASES = 6
N_SORTEIOS = 1000
CATEGORIAS = ["adulta", "classica", "narrativa", "educativa"]


def partes_do_corpus(y: np.ndarray, gv: np.ndarray) -> np.ndarray:
    """Coluna PARTE das frases de logits_agrupado, na mesma ordem (confere rotulo e video)."""
    import ast
    from pathlib import Path

    from fontes import normaliza

    fonte = ast.parse(Path(__file__).with_name("treino.py").read_text(encoding="utf-8"))
    excl = next(n.value for n in fonte.body if isinstance(n, ast.Assign) and n.targets[0].id == "TITULOS_EXCLUIDOS")
    excl = {normaliza(eval(compile(ast.Expression(e.args[0]), "", "eval"))) for e in excl.elts}
    with open(CORPUS, encoding="utf-8-sig") as fh:
        ls = [r for r in csv.DictReader(fh, delimiter=";") if normaliza(r["TITULO"]) not in excl]
    nomes = ["Negativo", "Neutro", "Positivo"]
    assert len(ls) == len(y) and all(nomes[a] == r["AS"].strip() for a, r in zip(y, ls))
    assert all(g == r["VIDEO"].strip() for g, r in zip(gv, ls))
    return np.array([r["PARTE"].strip()[:1].upper() for r in ls])  # I, M, F ou G


def decide(p: np.ndarray) -> np.ndarray:
    """Rebaixa se Negativo supera as outras duas classes na media (empate: nao rebaixa)."""
    return p[..., M.NEG] > np.maximum(p[..., 1], p[..., 2])


def main() -> None:
    prepara_saidas()
    d = np.load(RESULTADOS / "logits_agrupado.npz", allow_pickle=True)
    y, gv, gs, cat = d["rotulos"], d["grupo_video"], d["grupo_serie"], d["categoria"]
    parte = partes_do_corpus(y, gv)
    oh = np.eye(3)[y]
    res = {"min_frases": MIN_FRASES, "sorteios": N_SORTEIOS, "esquemas": {}}

    for e in ("video", "serie"):
        P = M.softmax(d[f"logits__{e}"])
        rng = np.random.default_rng(13)
        linhas = []
        for v in np.unique(gv):
            i = np.where(gv == v)[0]
            if len(i) < MIN_FRASES:
                continue
            blocos = [i[parte[i] == q] for q in "IMF"]
            if all(len(b) for b in blocos):
                s = np.stack([rng.choice(b, N_SORTEIOS) for b in blocos], 1)
            else:
                s = np.stack([rng.choice(i, 3, replace=False) for _ in range(N_SORTEIOS)])
            linhas.append({
                "video": str(v), "categoria": str(cat[i][0]), "n": int(len(i)),
                "por_parte": bool(all(len(b) for b in blocos)),
                "muda_modelo": float((decide(P[s].mean(1)) != decide(P[i].mean(0))).mean()),
                "muda_rotulo": float((decide(oh[s].mean(1)) != decide(oh[i].mean(0))).mean()),
            })
        mm = np.array([l["muda_modelo"] for l in linhas])
        mr = np.array([l["muda_rotulo"] for l in linhas])
        bl = {"n_videos": len(linhas), "n_por_parte": sum(l["por_parte"] for l in linhas),
              "muda_modelo": float(mm.mean()), "muda_rotulo": float(mr.mean()),
              "videos_acima_10": int((mm > 0.10).sum()), "videos_acima_25": int((mm > 0.25).sum()),
              "por_categoria": {}}
        for c in CATEGORIAS:
            m = np.array([l["categoria"] == c for l in linhas])
            if m.any():
                bl["por_categoria"][c] = {"n": int(m.sum()), "muda_modelo": float(mm[m].mean()),
                                          "acima_10": int((mm[m] > 0.10).sum())}

        # omissao falsa: rotulo Negativo entre os nao rebaixados
        pred = P.argmax(1)
        g = gs if e == "serie" else gv
        nao = pred != M.NEG

        def omissao(mask):
            n = int(mask.sum())
            return {"n": n, "n_neg": int((y[mask] == M.NEG).sum()), "taxa": float((y[mask] == M.NEG).mean()) if n else None}

        om = {"todas": omissao(nao), "amarela": omissao(pred == 1), "verde": omissao(pred == 2)}
        om["todas"]["ic"] = M.bootstrap_agrupado(
            g, lambda i: (y[i][pred[i] != M.NEG] == M.NEG).mean() if (pred[i] != M.NEG).any() else np.nan)
        om["por_categoria"] = {c: omissao(nao & (cat == c)) for c in CATEGORIAS}
        bl["omissao"] = om
        res["esquemas"][e] = bl
        print(e, json.dumps({k: v for k, v in bl.items()}, ensure_ascii=False)[:1400], "\n")

    with open(RESULTADOS / "amostragem.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
