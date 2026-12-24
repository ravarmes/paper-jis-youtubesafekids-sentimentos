"""Aplica os modelos do protocolo S aos textos que o prototipo le e as legendas reais.

Usa os pesos de dados-completos/pesos/ (particao 42, cinco sementes, esquemas por video e por
serie). Cada video e avaliado so pelos modelos que NAO o viram no treino. Guarda apenas
logits, por codigo de video ou linha do corpus: nenhum texto de terceiros e publicado.

Conjuntos (nome -> o que entra no classificador):
  de frase, todas as 2.722 do corpus de trabalho
    frase_ref          64 tokens, sem marcar negacao (a configuracao avaliada)
    frase_proto        128 tokens, com negacao marcada (a do prototipo)
  de video, os que tem frase de inicio, meio e fim
    titulo             so o titulo, como o prototipo publicado faz quando nao ha descricao
    titulo_frases      titulo + uma frase de cada parte
    titulo_frases_neg0 idem, sem marcar negacao
    titulo_frases_64   idem, sem marcar negacao e com 64 tokens
    frases3            as tres frases, sem titulo, sem marcar negacao
  de video, os que tem descricao coletada
    publicado          titulo + descricao (o prototipo como publicado)
    projetado          titulo + descricao + tres frases (o prototipo como projetado)
  de video, os que tem legenda automatica coletada
    projetado_asr      titulo + descricao + tres frases extraidas da legenda pelo prototipo
  de frase, as alinhadas com a legenda automatica
    asr                o trecho reconhecido; a frase original correspondente sai de frase_ref
Salvo indicacao, os conjuntos de video usam 128 tokens e negacao marcada.

Saida: resultados/logits_prototipo.npz
Uso:   python infere_textos.py   (GPU; alguns minutos)
"""

from __future__ import annotations

import csv
import json

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

import prototipo as P
import treino
from caminhos import BASE, RESULTADOS
from fontes import normaliza

COMPLETOS = BASE.parent / "dados-completos"
PESOS = COMPLETOS / "pesos"
PARTES = COMPLETOS / "sementes"


def logits(modelo, textos, tok, max_len) -> np.ndarray:
    out = []
    ordem = np.argsort([len(t) for t in textos])
    for i in range(0, len(ordem), 32):
        enc = tok([textos[j] for j in ordem[i : i + 32]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            out.append(modelo(**{k: v.to(treino.DEV) for k, v in enc.items()}).logits.float().cpu().numpy())
    z = np.concatenate(out)
    res = np.empty_like(z)
    res[ordem] = z
    return res


def main() -> None:
    itens = treino.carrega_corpus()
    with open(treino.CORPUS, encoding="utf-8-sig") as fh:
        brutas = list(csv.DictReader(fh, delimiter=";"))
    # linha do arquivo de cada item do corpus de trabalho
    linha = [i for i, r in enumerate(brutas) if normaliza(r["TITULO"]) not in treino.TITULOS_EXCLUIDOS]
    assert len(linha) == len(itens) and all(brutas[l]["FRASE"].strip().strip('"').strip() == x["texto"] for l, x in zip(linha, itens))
    gv = np.array([x["grupo_video"] for x in itens])

    vids = {}
    for k, (l, x) in enumerate(zip(linha, itens)):
        v = vids.setdefault(x["grupo_video"], {"titulo": x["titulo"], "partes": {}, "k": k, "series": set()})
        v["partes"].setdefault(brutas[l]["PARTE"].strip()[:1].upper(), x["texto"])
        v["series"].add(x["grupo_serie"])
    # Um codigo de video com frases de duas series junta dois videos (v093: um de South Park e
    # um de Rick and Morty). Nao ha um bloco unico para ele, e na particao por serie suas frases
    # caem em folds diferentes: fica fora dos conjuntos de video.
    mistos = sorted(v for v in vids if len(vids[v]["series"]) > 1)
    if mistos:
        print(f"fora dos conjuntos de video (codigo com mais de uma serie): {mistos}", flush=True)
    coleta = {}
    for arq in (COMPLETOS / "youtube").glob("*.json"):
        r = json.load(open(arq, encoding="utf-8"))
        if not r.get("erro") and "descricao" in r:
            coleta[r["video"]] = r

    conj: dict[str, tuple[list[str], list, int]] = {}  # nome -> (textos, chaves, max_len)
    T = [x["texto"] for x in itens]
    conj["frase_ref"] = (T, list(range(len(T))), 64)
    conj["frase_proto"] = ([P.prepara(t) for t in T], list(range(len(T))), 128)
    com3 = [v for v in vids if v not in mistos and all(p in vids[v]["partes"] for p in "IMF")]
    tres = {v: " ".join(vids[v]["partes"][p] for p in "IMF") for v in com3}
    tit = {v: vids[v]["titulo"] for v in vids}
    conj["titulo"] = ([P.prepara(P.bloco(tit[v])) for v in com3], com3, 128)
    conj["titulo_frases"] = ([P.prepara(P.bloco(tit[v], "", tres[v])) for v in com3], com3, 128)
    conj["titulo_frases_neg0"] = ([P.prepara(P.bloco(tit[v], "", tres[v]), False) for v in com3], com3, 128)
    conj["titulo_frases_64"] = ([P.prepara(P.bloco(tit[v], "", tres[v]), False) for v in com3], com3, 64)
    conj["frases3"] = ([P.prepara(tres[v], False) for v in com3], com3, 128)
    cd = [v for v in com3 if v in coleta]
    if cd:
        d = {v: coleta[v]["descricao"] for v in cd}
        conj["publicado"] = ([P.prepara(P.bloco(tit[v], d[v])) for v in cd], cd, 128)
        conj["projetado"] = ([P.prepara(P.bloco(tit[v], d[v], tres[v])) for v in cd], cd, 128)
    cl = [v for v in vids if v not in mistos and (coleta.get(v, {}).get("legendas") or {}).get("automatica")]
    if cl:
        asr = {v: " ".join(P.frases_da_legenda([s["x"] for s in coleta[v]["legendas"]["automatica"]]).values()) for v in cl}
        conj["projetado_asr"] = ([P.prepara(P.bloco(tit[v], coleta[v]["descricao"], asr[v])) for v in cl], cl, 128)
    alin = COMPLETOS / "legendas-alinhadas.json"
    if alin.exists():
        inv = {l: k for k, l in enumerate(linha)}
        pares = [p for p in json.load(open(alin, encoding="utf-8"))["pares"] if p["linha"] in inv]
        conj["asr"] = ([p["asr"] for p in pares], [inv[p["linha"]] for p in pares], 64)

    tok = treino.tokenizador()
    saida, n_tok = {}, {}
    for nome, (tx, ch, ml) in conj.items():
        saida[f"{nome}__chave"] = np.array(ch)
        n_tok[nome] = [len(x) for x in tok(tx, truncation=False)["input_ids"]]
        saida[f"{nome}__ntokens"] = np.array(n_tok[nome], np.int32)
    if cd:  # quantos tokens titulo + descricao ocupam antes das tres frases
        saida["projetado__antes"] = np.array([len(x) for x in tok([P.prepara(P.bloco(tit[v], d[v])) for v in cd], truncation=False)["input_ids"]], np.int32)
    if "asr" in conj:
        saida["asr__wer"] = np.array([p["wer"] for p in pares], np.float32)

    cfg = AutoConfig.from_pretrained(treino.MODELO, num_labels=3, local_files_only=True)
    modelo = AutoModelForSequenceClassification.from_config(cfg)
    for esquema in ("video", "serie"):
        for ts in range(1, 6):
            arqs = [PESOS / f"base_p42_s{ts}_{esquema}_f{k}.pt" for k in range(5)]
            if not all(a.exists() for a in arqs):
                continue
            fold = np.full(len(itens), -1)
            for k in range(5):
                fold[np.load(PARTES / f"base_p42_s{ts}_{esquema}_f{k}.npz")["idx"]] = k
            fv = {v: int(fold[vids[v]["k"]]) for v in vids}
            assert all(len(set(fold[gv == v])) == 1 for v in vids if v not in mistos)
            z = {n: np.full((len(c[0]), 3), np.nan, np.float32) for n, c in conj.items()}
            for k, a in enumerate(arqs):
                modelo.load_state_dict(torch.load(a, map_location="cpu", weights_only=True))
                m = modelo.float().to(treino.DEV).eval()
                for n, (tx, ch, ml) in conj.items():
                    f = np.array([fold[c] if isinstance(c, int) else fv[c] for c in ch])
                    i = np.where(f == k)[0]
                    if len(i):
                        z[n][i] = logits(m, [tx[j] for j in i], tok, ml)
            for n, a in z.items():
                assert not np.isnan(a).any(), n
                saida[f"{n}__{esquema}_s{ts}"] = a
            print(esquema, ts, flush=True)
    np.savez_compressed(RESULTADOS / "logits_prototipo.npz", **saida)


if __name__ == "__main__":
    main()
