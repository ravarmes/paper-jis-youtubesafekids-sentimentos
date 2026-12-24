"""Protocolo S: quanto dos resultados depende da semente e do tamanho do treino.

Le os treinos de protocolo_sementes.py e responde:

  1. variacao    media, desvio-padrao e amplitude de cada metrica entre sementes de TREINO
                 (particao fixa) e entre sementes de PARTICAO (treino fixo), nos tres
                 esquemas do protocolo G; idem para o ensemble do protocolo R.
  2. tamanho     a diferenca entre esquemas quando todos os modelos treinam com o mesmo
                 numero de frases.
  3. legenda     material nao visto E texto degradado ao mesmo tempo: as variantes do
                 protocolo R aplicadas aos folds por video e por serie.
  4. publico     efeito de equilibrar classe e publico no treino sobre o conteudo infantil.
  5. conclusoes  calibracao e captura de erros de fronteira repetidas por semente, para
                 saber se as conclusoes das RQ3 e RQ4 dependem de uma execucao.

Desvio-padrao amostral (ddof=1). As diferencas sao pareadas pela semente de treino.

Entrada: dados-completos/sementes/*.npz, se existirem (grava resultados/logits_sementes.npz),
         ou resultados/logits_sementes.npz.
Saida:   resultados/sementes.json
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

import metricas as M
from analise_deferencia import sinais_de
from analise_generalizacao import rebaixamento_videos
from caminhos import BASE, RESULTADOS, prepara_saidas

PARTES = BASE.parent / "dados-completos" / "sementes"
PUBLICADO = RESULTADOS / "logits_sementes.npz"
N_FOLDS = 5


def consolida() -> None:
    """Junta os parciais completos num arquivo unico: {run}__{variante} = logits [n, ...]."""
    if not PARTES.is_dir():
        return
    runs = defaultdict(dict)
    for p in PARTES.glob("*_f?.npz"):
        runs[p.stem[:-3]][int(p.stem[-1])] = p
    n = len(np.load(RESULTADOS / "logits_agrupado.npz", allow_pickle=True)["rotulos"])
    saida = {}
    for nome, fs in sorted(runs.items()):
        if len(fs) < N_FOLDS:
            print(f"  incompleto, ignorado: {nome} ({len(fs)}/{N_FOLDS})")
            continue
        ds = [np.load(fs[k], allow_pickle=True) for k in range(N_FOLDS)]
        saida[f"{nome}__ntreino"] = np.array([int(d["n_treino"]) for d in ds])
        if nome.startswith("referencia"):
            saida[f"{nome}__z"] = np.stack([d["z__limpo"] for d in ds])  # [fold, n_teste, 3]
            saida["idx_teste"] = ds[0]["idx"]
            continue
        fold = np.full(n, -1, np.int8)
        for k, d in enumerate(ds):
            fold[d["idx"]] = k
        assert (fold >= 0).all(), nome
        saida[f"{nome}__fold"] = fold
        for v in [f[3:] for f in ds[0].files if f.startswith("z__")]:
            z = np.full(((ds[0][f"z__{v}"].shape[0],) if v != "limpo" else ()) + (n, 3), np.nan, np.float32)
            for d in ds:
                z[..., d["idx"], :] = d[f"z__{v}"]
            saida[f"{nome}__{v}"] = z.astype(np.float16) if v != "limpo" else z
    if saida:
        np.savez_compressed(PUBLICADO, **saida)
        print(f"{PUBLICADO.name}: {sum(k.endswith('__ntreino') for k in saida)} execucoes completas")


def duracao() -> dict | None:
    """Minutos de cada treino, do registro da execucao (fora do repositorio publico).

    Um treino de teste rodou antes do registro e nao tem duracao: o total e estimado pela media
    dos treinos registrados vezes o numero de treinos.
    """
    log = PARTES / "execucao.log"
    if not log.exists():
        return None
    m = [float(x) for x in re.findall(r"treinado em ([0-9.]+) min", log.read_text(encoding="utf-8", errors="replace"))]
    n = len(list(PARTES.glob("*_f?.npz")))
    return {"n_treinos": n, "n_registrados": len(m), "mediana_min": float(np.median(m)),
            "horas_estimadas": float(np.mean(m) * n / 60)} if m else None


def med(v) -> dict:
    v = np.array(v, float)
    return {"media": float(v.mean()), "dp": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v)), "valores": v.round(5).tolist()}


def basicas(y, pred) -> dict:
    pc = M.por_classe(y, pred)
    return {"f1_macro": pc["f1_macro"], "f1_neg": pc["neg"]["f1"], "f1_neu": pc["neu"]["f1"], "f1_pos": pc["pos"]["f1"],
            "recall_neg": pc["neg"]["recall"], "precisao_neg": pc["neg"]["precisao"], "acuracia": pc["acuracia"],
            "fronteira": float(M.erro_fronteira(y, pred).mean())}


def resume(lista: list[dict]) -> dict:
    return {k: med([x[k] for x in lista]) for k in lista[0]}


def cruzada(z, y, fold):
    """Temperatura de ajuste cruzado: a de cada fold vem dos outros quatro."""
    p, ts = np.zeros(z.shape, float), []
    for k in range(N_FOLDS):
        t = M.ajusta_temperatura(z[fold != k], y[fold != k])
        p[fold == k] = M.softmax(z[fold == k], t)
        ts.append(t)
    return p, float(np.mean(ts))


def main() -> None:
    prepara_saidas()
    consolida()
    s = np.load(PUBLICADO)
    g = np.load(RESULTADOS / "logits_agrupado.npz", allow_pickle=True)
    y, cat, gv = g["rotulos"], g["categoria"], g["grupo_video"]
    infantil = np.isin(cat, ["narrativa", "educativa"])
    t_ref = json.load(open(RESULTADOS / "calibracao.json", encoding="utf-8"))["referencia"]["temperatura"]
    tem = lambda b, p, ts, e: f"{b}_p{p}_s{ts}_{e}__limpo" in s.files
    z = lambda b, p, ts, e, v="limpo": s[f"{b}_p{p}_s{ts}_{e}__{v}"].astype(float)
    res: dict = {}
    antigo = json.load(open(RESULTADOS / "sementes.json", encoding="utf-8")) if (RESULTADOS / "sementes.json").exists() else {}
    res["custo"] = duracao() or antigo.get("custo")

    # 1. variacao
    var, b42 = {}, {}
    for e in ("frase", "video", "serie"):
        ts_ok = [ts for ts in range(1, 6) if tem("base", 42, ts, e)]
        ps_ok = [p for p in range(42, 47) if tem("base", p, 1, e)]
        b42[e] = {ts: basicas(y, z("base", 42, ts, e).argmax(1)) for ts in ts_ok}
        var[e] = {"treino": resume(list(b42[e].values())),
                  "particao": resume([basicas(y, z("base", p, 1, e).argmax(1)) for p in ps_ok])}
    res["variacao"] = var
    res["diferencas"] = {}
    for e in ("video", "serie"):
        com = sorted(set(b42["frase"]) & set(b42[e]))
        dp = [p for p in range(42, 47) if tem("base", p, 1, e) and tem("base", p, 1, "frase")]
        f = lambda p, q: basicas(y, z("base", p, 1, q).argmax(1))["f1_macro"]
        res["diferencas"][e] = {
            "treino": med([b42["frase"][t]["f1_macro"] - b42[e][t]["f1_macro"] for t in com]),
            "particao": med([f(p, "frase") - f(p, e) for p in dp]),
            "recall_neg": med([b42["frase"][t]["recall_neg"] - b42[e][t]["recall_neg"] for t in com])}

    # 2. tamanho pareado
    ts_p = [ts for ts in range(1, 4) if all(tem("pareado", 42, ts, e) for e in ("frase", "video", "serie"))]
    if ts_p:
        pr = {e: {ts: basicas(y, z("pareado", 42, ts, e).argmax(1)) for ts in ts_p} for e in ("frase", "video", "serie")}
        res["pareado"] = {
            "n_treino": int(s[f"pareado_p42_s{ts_p[0]}_frase__ntreino"].max()),
            "esquemas": {e: resume(list(pr[e].values())) for e in pr},
            "diferencas": {e: med([pr["frase"][t]["f1_macro"] - pr[e][t]["f1_macro"] for t in ts_p]) for e in ("video", "serie")},
            # a mesma diferenca sem o controle, com as mesmas sementes de treino, para comparar
            "diferencas_sem_controle": {e: med([b42["frase"][t]["f1_macro"] - b42[e][t]["f1_macro"] for t in ts_p]) for e in ("video", "serie")}}
        assert all(len(set(s[f"pareado_p42_s{t}_{e}__ntreino"])) == 1 for t in ts_p for e in pr)

    # 3. legenda e ruido sobre material nao visto
    res["ruido"] = {}
    for e in ("video", "serie"):
        runs = [f"base_p42_s{ts}_{e}" for ts in range(1, 6) if tem("base", 42, ts, e)]
        nomes = [k.split("__")[1] for k in s.files if k.startswith(runs[0] + "__") and k.split("__")[1] not in ("fold", "ntreino")]
        bl = {}
        for v in nomes:
            linhas = []
            for r in runs:
                limpo = s[f"{r}__limpo"].argmax(1) == M.NEG
                tref = M.ajusta_temperatura(s[f"{r}__limpo"].astype(float), y)
                arr = s[f"{r}__{v}"].astype(float)
                arr = arr[None] if arr.ndim == 2 else arr
                for a in arr:
                    pred = a.argmax(1)
                    reb = pred == M.NEG
                    linhas.append({**basicas(y, pred), "muda_rebaixa": float((reb != limpo).mean()),
                                   "novos": float((reb & ~limpo).mean()), "perdidos": float((~reb & limpo).mean()),
                                   "ece": M.ece_topo(M.softmax(a, tref), y), "conf": float(M.softmax(a).max(1).mean())})
            bl[v] = resume(linhas)
        res["ruido"][e] = bl

    # 4. equilibrio por publico
    res["publico"] = {}
    for e in ("video", "serie"):
        ts_b = [ts for ts in range(1, 4) if tem("publico", 42, ts, e) and tem("base", 42, ts, e)]
        if not ts_b:
            continue

        def infantis(b, ts):
            zz = z(b, 42, ts, e)
            pred, p = zz.argmax(1), M.softmax(zz)
            n = cat == "narrativa"
            rv = rebaixamento_videos(y, p, gv, cat)
            vp = [l for c in ("narrativa", "educativa") for l in rv[c]["videos_rebaixados"]]
            return {**basicas(y, pred),
                    "narr_recall": float((pred[n & (y == 0)] == 0).mean()),
                    "narr_precisao": float((y[n & (pred == 0)] == 0).mean()) if (n & (pred == 0)).any() else np.nan,
                    "inf_pred_neg": int((pred[infantil] == 0).sum()),
                    "inf_videos_indevidos": sum(v["rebaixa_modelo"] and not v["rebaixa_oraculo"] for v in vp),
                    "inf_videos_certos": sum(v["rebaixa_modelo"] and v["rebaixa_oraculo"] for v in vp)}

        A, B = [infantis("base", t) for t in ts_b], [infantis("publico", t) for t in ts_b]
        res["publico"][e] = {"base": resume(A), "equilibrado": resume(B),
                             "diferenca": {k: med([b[k] - a[k] for a, b in zip(A, B)]) for k in A[0]}}

    # 5. as conclusoes das RQ3 e RQ4, por semente
    res["conclusoes"] = {}
    for e in ("frase", "video", "serie"):
        linhas = []
        for ts in b42[e]:
            zz, fold = z("base", 42, ts, e), s[f"base_p42_s{ts}_{e}__fold"]
            p0 = M.softmax(zz)
            pc, t = cruzada(zz, y, fold)
            alvo = M.erro_fronteira(y, pc.argmax(1))
            cap = {k: M.captura_por_orcamento(v, alvo, [0.10])["0.10"] for k, v in sinais_de(pc).items()}
            rv = rebaixamento_videos(y, p0, gv, cat)
            lv = sum(rv[c]["rebaixa_modelo_nao_oraculo"] + rv[c]["oraculo_nao_modelo"] for c in ("adulta", "classica", "narrativa", "educativa"))
            linhas.append({"temperatura": t, "ece_antes": M.ece_topo(p0, y), "ece_depois": M.ece_topo(pc, y),
                           "ece_tref": M.ece_topo(M.softmax(zz, t_ref), y), "frac_alta": float((p0.max(1) >= .99).mean()),
                           "videos_concordam": rv["_n_videos"] - lv,
                           "inf_videos_indevidos": sum(rv[c]["rebaixa_modelo_nao_oraculo"] for c in ("narrativa", "educativa")),
                           "cap_confianca": cap["confianca"], "cap_decisao": cap["decisao"], "cap_meio": cap["meio"],
                           "ganho_decisao": cap["decisao"] - cap["confianca"], "ganho_meio": cap["meio"] - cap["confianca"]})
        res["conclusoes"][e] = resume(linhas)

    # protocolo R por semente
    yt = y[s["idx_teste"]] if "idx_teste" in s.files else None
    R = [s[f"referencia_p42_s{t}_referencia__z"].astype(float) for t in range(1, 6) if f"referencia_p42_s{t}_referencia__z" in s.files]
    if R:
        res["referencia"] = {"ensemble": resume([basicas(yt, M.ensemble(r).argmax(1)) for r in R]),
                             "modelo_unico": resume([basicas(yt, m.argmax(1)) for r in R for m in r])}

    with open(RESULTADOS / "sementes.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    for e, b in var.items():
        print(f"{e:6s} F1 treino {b['treino']['f1_macro']['media']:.3f}±{b['treino']['f1_macro']['dp']:.3f} (n={b['treino']['f1_macro']['n']})"
              f" | particao {b['particao']['f1_macro']['media']:.3f}±{b['particao']['f1_macro']['dp']:.3f} (n={b['particao']['f1_macro']['n']})")
    for k, v in res["diferencas"].items():
        print("frase -", k, {a: f"{b['media']:.3f}±{b['dp']:.3f}" for a, b in v.items()})
    if "pareado" in res:
        print("pareado", {e: f"{v['media']:.3f}±{v['dp']:.3f}" for e, v in res["pareado"]["diferencas"].items()})


if __name__ == "__main__":
    main()
