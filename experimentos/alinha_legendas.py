"""Encontra, na legenda automatica de cada video, o trecho que corresponde a cada frase do corpus.

As frases do corpus foram transcritas e selecionadas a mao; a legenda automatica do mesmo
video contem, em algum ponto, o que um reconhecedor de fala real ouviu naquele trecho. O
alinhamento desliza uma janela de palavras sobre a legenda (com tamanho entre 70% e 140% do da
frase) e fica com a de menor distancia de edicao por palavra. So se aceita o par com taxa de
erro por palavra (WER, sobre texto normalizado) ate LIMITE: acima disso nao ha como distinguir
erro de reconhecimento de trecho errado.

Grava dados-completos/legendas-alinhadas.json, que nao e publicado (texto de terceiros), e
resultados/legendas_resumo.json, so com contagens: quantas palavras de cada frase a legenda
conserva, separando os palavroes de uma lista fixa (PALAVROES) das demais palavras.
Sem torch.

Uso: python alinha_legendas.py
"""

from __future__ import annotations

import csv
import json
import re

import numpy as np

from caminhos import BASE, CORPUS, RESULTADOS
from fontes import normaliza

COMPLETOS = BASE.parent / "dados-completos"
COLETA = COMPLETOS / "youtube"
DESTINO = COMPLETOS / "legendas-alinhadas.json"
LIMITE = 0.5
MIN_PALAVRAS = 4
# Palavroes comuns no portugues do Brasil, ja normalizados (sem acento, minusculas). Lista fixa,
# escrita antes da contagem; ficaram de fora palavras com sentido comum frequente (como "pau").
PALAVROES = {"porra", "caralho", "merda", "merdas", "foda", "fodase", "foder", "fodido", "fodida", "puta", "puto",
             "putas", "putos", "cacete", "cu", "cuzao", "buceta", "bosta", "cagar", "cagou", "viado", "arrombado",
             "desgracado", "desgracada", "babaca", "otario", "piroca"}


def distancia(a: list, b: list) -> int:
    """Levenshtein."""
    ant = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        atual = np.empty_like(ant)
        atual[0] = i
        sub = ant[:-1] + np.array([x != y for y in b])
        for j in range(1, len(b) + 1):
            atual[j] = min(sub[j - 1], ant[j] + 1, atual[j - 1] + 1)
        ant = atual
    return int(ant[-1])


def melhor_janela(frase: list[str], legenda: list[str]) -> tuple[float, int, int]:
    n, alvo = len(frase), set(frase)
    na_frase = np.concatenate([[0], np.cumsum([w in alvo for w in legenda])])
    melhor = (9.9, 0, 0)
    for tam in sorted({max(1, round(n * f)) for f in (0.7, 0.85, 1.0, 1.15, 1.4)}):
        if tam > len(legenda):
            continue
        # so vale calcular a distancia onde ja ha palavras em comum suficientes
        comuns = na_frase[tam:] - na_frase[:-tam]
        for i in np.argsort(-comuns, kind="stable")[:25]:
            if comuns[i] < (1 - LIMITE) * n:
                break
            d = distancia(frase, legenda[i : i + tam]) / n
            if d < melhor[0]:
                melhor = (d, int(i), int(i + tam))
    return melhor


def resumo(linhas: list[dict], pares: list[dict], mascaras: int) -> None:
    """Quantas palavras da frase reaparecem na legenda, palavroes e demais, no total e nas Negativas."""
    cont = {g: {"palavroes": [0, 0], "outras": [0, 0], "frases_com_palavrao": 0, "frases_palavrao_omitido": 0, "frases": 0}
            for g in ("todas", "negativas")}
    for p in pares:
        frase = normaliza(linhas[p["linha"]]["FRASE"]).split()
        ouvido = set(normaliza(p["asr"]).split())
        grupos = ["todas"] + (["negativas"] if linhas[p["linha"]]["AS"].strip() == "Negativo" else [])
        pal = [w for w in frase if w in PALAVROES]
        for g in grupos:
            c = cont[g]
            c["frases"] += 1
            for w in frase:
                k = "palavroes" if w in PALAVROES else "outras"
                c[k][0] += 1
                c[k][1] += w in ouvido
            c["frases_com_palavrao"] += bool(pal)
            c["frases_palavrao_omitido"] += any(w not in ouvido for w in pal)
    for c in cont.values():
        for k in ("palavroes", "outras"):
            n, mantidas = c[k]
            c[k] = {"n": n, "mantidas": mantidas, "taxa": mantidas / n if n else None}
    w = np.array([p["wer"] for p in pares])
    saida = {"n_pares": len(pares), "mascaras_na_legenda": mascaras, "wer_medio": float(w.mean()) if len(w) else None, "contagens": cont,
             "lista": sorted(PALAVROES)}
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS / "legendas_resumo.json", "w", encoding="utf-8") as fh:
        json.dump(saida, fh, indent=1, ensure_ascii=False)


def main() -> None:
    with open(CORPUS, encoding="utf-8-sig") as fh:
        linhas = list(csv.DictReader(fh, delimiter=";"))
    pares, n_videos, sem_par, curtas, mascaras = [], 0, 0, 0, 0
    for arq in sorted(COLETA.glob("*.json")):
        reg = json.load(open(arq, encoding="utf-8"))
        leg = (reg.get("legendas") or {}).get("automatica")
        if not leg:
            continue
        n_videos += 1
        texto_leg = " ".join(s["x"] for s in leg)
        mascaras += len(re.findall(r"\[\W*_+\W*\]", texto_leg))  # o YouTube troca alguns palavroes por [ __ ]
        brutas = texto_leg.split()
        norm = [normaliza(w) for w in brutas]
        uteis = [i for i, w in enumerate(norm) if w and not brutas[i].startswith("[")]
        texto = [norm[i] for i in uteis]
        for i, r in enumerate(linhas):
            if r["VIDEO"].strip() != reg["video"]:
                continue
            f = normaliza(r["FRASE"]).split()
            if len(f) < MIN_PALAVRAS:
                curtas += 1
                continue
            d, a, b = melhor_janela(f, texto)
            if d <= LIMITE:
                pares.append({"linha": i, "video": reg["video"], "wer": round(d, 4), "n": len(f),
                              "asr": " ".join(brutas[uteis[a] : uteis[b - 1] + 1])})
            else:
                sem_par += 1
    resumo(linhas, pares, mascaras)
    json.dump({"limite": LIMITE, "min_palavras": MIN_PALAVRAS, "n_videos": n_videos, "sem_par": sem_par,
               "curtas": curtas, "pares": pares}, open(DESTINO, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    w = np.array([p["wer"] for p in pares])
    print(f"{n_videos} videos com legenda automatica; {len(pares)} frases alinhadas, {sem_par} sem par, {curtas} curtas")
    if len(w):
        print(f"WER medio {w.mean():.3f}, mediana {np.median(w):.3f}, sem erro {np.mean(w == 0):.2f}")


if __name__ == "__main__":
    main()
