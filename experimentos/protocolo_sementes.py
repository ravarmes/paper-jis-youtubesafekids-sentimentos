"""Protocolo S: variacao entre sementes, tamanho do treino e equilibrio por publico.

POR QUE
-------
Os protocolos R e G fazem um treino por fold, com uma semente. Isso deixa tres perguntas
abertas, e este script treina o necessario para responde-las:

  base        quanto do resultado muda so com a semente de TREINO (inicializacao da camada
              de saida, sobreamostragem, ordem dos lotes, dropout), com a particao fixa; e
              quanto muda com a semente da PARTICAO, com a de treino fixa?
  pareado     a queda em series nao vistas vem de treinar com menos frases? Os folds por
              serie sao desiguais. Aqui todos os modelos dos tres esquemas treinam com o
              MESMO numero de frases: o menor conjunto de treino entre todos os folds.
  publico     o modelo reconhece mais negatividade em conteudo infantil se o treino
              equilibrar classe E publico? Sobreamostra cada celula classe x publico
              (infantil; adulto ou classico) ate a maior celula.
  referencia  variacao do protocolo R (ensemble, teste retido) com a semente de treino.

A receita e a de treino.py, sem mudanca. Cada treino tem semente propria, derivada da
semente de treino e do fold, e por isso nao depende dos anteriores: a execucao pode parar e
ser retomada. Cada treino grava um .npz parcial; analise_sementes.py junta todos em
resultados/logits_sementes.npz, que e o arquivo publicado.

Nos esquemas por video e por serie do bloco base, cada modelo tambem avalia o fold retido em
formato de legenda e com ruido (as variantes do protocolo R): e o efeito combinado de
material nao visto e texto degradado. Os pesos desses modelos (particao 42) ficam em
dados-completos/pesos/, fora do repositorio, para analise_prototipo.py e
infere_textos.py.

Uso:   python protocolo_sementes.py [--blocos base pareado publico referencia]
Parar: crie o arquivo vazio dados-completos/sementes/PARAR. O treino em curso termina, e
       gravado, e o programa sai. O mesmo comando retoma do primeiro treino que falta.
Custo: ~235 treinos de BERTimbau; cerca de 9 h numa RTX 4050 de notebook.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import treino
from caminhos import BASE
from protocolo_referencia import variantes
from treino import N_FOLDS, SEED

PARTES = BASE.parent / "dados-completos" / "sementes"
PESOS = BASE.parent / "dados-completos" / "pesos"
PARAR = PARTES / "PARAR"  # pedido de parada entre um treino e outro
SEMENTES_TREINO = [1, 2, 3, 4, 5]
SEMENTES_PARTICAO = [43, 44, 45, 46]  # alem da 42, a de referencia
ESQUEMAS = ["serie", "video", "frase"]
INFANTIL = ("narrativa", "educativa")


def folds(esquema: str, y: np.ndarray, itens: list[dict], semente: int) -> np.ndarray:
    """Fold de cada frase. Com semente=42 e identico ao do protocolo G."""
    fold = np.full(len(y), -1, np.int8)
    if esquema == "frase":
        partes = StratifiedKFold(N_FOLDS, shuffle=True, random_state=semente).split(np.zeros(len(y)), y)
    else:
        g = np.array([x["grupo_video" if esquema == "video" else "grupo_serie"] for x in itens])
        partes = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=semente).split(np.zeros(len(y)), y, g)
    for k, (_, te) in enumerate(partes):
        fold[te] = k
    assert (fold >= 0).all()
    return fold


def semeia(ts: int, k: int) -> np.random.Generator:
    s = 1000 * ts + k
    random.seed(s)
    torch.manual_seed(s)
    return np.random.default_rng(s)


def reduz(tr: np.ndarray, y: np.ndarray, n: int, rng) -> np.ndarray:
    """Subamostra estratificada por classe, com exatamente n frases."""
    if len(tr) <= n:
        return tr
    quota = {c: n * (y[tr] == c).mean() for c in range(3)}
    tam = {c: int(quota[c]) for c in quota}
    for c in sorted(quota, key=lambda c: tam[c] - quota[c])[: n - sum(tam.values())]:
        tam[c] += 1
    return np.sort(np.concatenate([rng.choice(tr[y[tr] == c], tam[c], replace=False) for c in range(3)]))


def equilibra_publico(tr: np.ndarray, y: np.ndarray, infantil: np.ndarray, rng) -> np.ndarray:
    """Sobreamostra cada celula classe x publico ate a maior. As classes saem iguais."""
    cel = [tr[(y[tr] == c) & (infantil[tr] == p)] for c in range(3) for p in (True, False)]
    alvo = max(map(len, cel))
    return np.concatenate([np.concatenate([i, rng.choice(i, alvo - len(i), replace=True)]) for i in cel if len(i)])


def mantem_acordado() -> None:
    """Evita a suspensao do Windows enquanto o processo estiver vivo (nao muda a configuracao)."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def tarefas(blocos: list[str]) -> list[dict]:
    t = []
    if "base" in blocos:
        t += [dict(bloco="base", ps=SEED, ts=ts, esquema=e) for ts in SEMENTES_TREINO for e in ESQUEMAS]
    if "pareado" in blocos:
        t += [dict(bloco="pareado", ps=SEED, ts=ts, esquema=e) for ts in SEMENTES_TREINO[:3] for e in ESQUEMAS]
    if "publico" in blocos:
        t += [dict(bloco="publico", ps=SEED, ts=ts, esquema=e) for ts in SEMENTES_TREINO[:3] for e in ("video", "serie")]
    if "base" in blocos:
        t += [dict(bloco="base", ps=ps, ts=1, esquema=e) for ps in SEMENTES_PARTICAO for e in ESQUEMAS]
    if "referencia" in blocos:
        t += [dict(bloco="referencia", ps=SEED, ts=ts, esquema="referencia") for ts in SEMENTES_TREINO]
    return [dict(x, fold=k) for x in t for k in range(N_FOLDS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocos", nargs="+", default=["base", "pareado", "publico", "referencia"])
    ap.add_argument("--max", type=int, default=0, help="para depois de N treinos (teste)")
    args = ap.parse_args()
    mantem_acordado()
    PARTES.mkdir(parents=True, exist_ok=True)
    PESOS.mkdir(parents=True, exist_ok=True)
    PARAR.unlink(missing_ok=True)  # sobra de uma execucao anterior nao impede a retomada

    itens = treino.carrega_corpus()
    textos = [x["texto"] for x in itens]
    y = np.array([x["rotulo"] for x in itens])
    infantil = np.array([x["categoria"] in INFANTIL for x in itens])
    var = variantes(textos)
    tok = treino.tokenizador()

    cache: dict[tuple, np.ndarray] = {}

    def fold_de(e, ps):
        if (e, ps) not in cache:
            cache[(e, ps)] = folds(e, y, itens, ps)
        return cache[(e, ps)]

    n_min = min(int((fold_de(e, SEED) != k).sum()) for e in ESQUEMAS for k in range(N_FOLDS))
    idx_teste, _, folds_ref = treino.particao_referencia(y, np.random.default_rng(SEED))

    lista = tarefas(args.blocos)
    print(f"{len(lista)} treinos; tamanho pareado = {n_min} frases", flush=True)
    feitos, t0 = 0, time.time()
    for t in lista:
        nome = f"{t['bloco']}_p{t['ps']}_s{t['ts']}_{t['esquema']}_f{t['fold']}"
        arq = PARTES / f"{nome}.npz"
        if arq.exists():
            continue
        if PARAR.exists():
            PARAR.unlink()
            print(f"parada pedida: {feitos} treinos nesta execucao, todos gravados", flush=True)
            return
        k, e = t["fold"], t["esquema"]
        rng = semeia(t["ts"], k)
        if t["bloco"] == "referencia":
            tr = np.array([i for j in range(N_FOLDS) if j != k for i in folds_ref[j]])
            te = idx_teste
        else:
            f = fold_de(e, t["ps"])
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
        if t["bloco"] == "pareado":
            tr = reduz(tr, y, n_min, rng)
        elif t["bloco"] == "publico":
            tr = equilibra_publico(tr, y, infantil, rng)
        try:
            modelo = treino.treina_fold([textos[i] for i in tr], y[tr], tok, rng, nome)
            saida = {"limpo": treino.logits(modelo, [textos[i] for i in te], tok)}
            if t["bloco"] == "base" and e != "frase":
                for v, versoes in var.items():
                    if v != "limpo":
                        saida[v] = np.stack([treino.logits(modelo, [vs[i] for i in te], tok) for vs in versoes])
                if t["ps"] == SEED:
                    torch.save({n: p.half().cpu() if p.is_floating_point() else p.cpu()
                                for n, p in modelo.state_dict().items()}, PESOS / f"{nome}.pt")
            treino.libera(modelo)
        except Exception:
            traceback.print_exc()
            torch.cuda.empty_cache()
            continue
        tmp = arq.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, idx=te, n_treino=len(tr), meta=np.array(json.dumps(t)),
                            **{f"z__{n}": z.astype(np.float32) for n, z in saida.items()})
        tmp.replace(arq)
        feitos += 1
        f1 = np.mean([2 * ((p := saida["limpo"].argmax(1)) == c)[y[te] == c].sum() / max(1, (p == c).sum() + (y[te] == c).sum()) for c in range(3)])
        print(f"[{feitos}] {nome} n={len(tr)} F1={f1:.3f} | {(time.time()-t0)/60:.0f} min", flush=True)
        if args.max and feitos >= args.max:
            return
    faltam = [t for t in lista if not (PARTES / f"{t['bloco']}_p{t['ps']}_s{t['ts']}_{t['esquema']}_f{t['fold']}.npz").exists()]
    print(f"fim: {feitos} treinos nesta execucao, {len(faltam)} faltando", flush=True)


if __name__ == "__main__":
    main()
