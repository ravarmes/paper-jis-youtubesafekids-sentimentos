"""Revisao cega dos rotulos (parte 1): votos, rotulo novo e concordancia.

636 frases distintas do corpus foram rotuladas de novo por tres pessoas que viram so a frase,
sem o rotulo do corpus, sem o video e sem saber por que a frase estava na amostra. As frases
vem de tres grupos, que se sobrepoem:

  TRIAGEM = 1       frases cujo rotulo do corpus (AS) parecia contradizer a rubrica;
  CONTROLE = 1      sorteio de ate 75 frases por categoria de conteudo;
  NEG_INFANTIL = 1  todas as frases Negativas de conteudo infantil.

Regras fixadas antes de abrir as planilhas devolvidas:

  1. o rotulo novo e a maioria dos tres votos;
  2. tres votos diferentes: decide o anotador 1, numa planilha so com a frase;
  3. kappa e erro que escapou a triagem saem so das linhas de controle, por categoria
     (as frases marcadas sao mais dificeis que a media);
  4. o corpus guarda o rotulo anterior em outra coluna.

Medidas, todas gravadas em resultados/reanotacao.json:

  - concordancia entre os tres (Fleiss; Cohen e acordo por par) nas linhas de controle, geral e
    por categoria, com intervalo de bootstrap reamostrado dentro de cada categoria;
  - taxa de rotulo trocado nas linhas de controle que a triagem nao marcou (erro que escapou);
  - taxa de rotulo trocado nas frases marcadas pela triagem;
  - destino das Negativas de conteudo infantil;
  - transicoes AS -> rotulo novo nas 636 frases.

Entrada: dados/reanotacao.csv (uma linha por frase: rotulo anterior AS_ANTERIOR, votos R1, R2, R3 e DESEMPATE).
Dentro do monorepo do artigo, se houver planilhas devolvidas em
dados-completos/reanotacao/triagem/devolvidas/, elas sao conferidas contra chave-parte1.csv e
contra as correcoes registradas em correcoes.csv, e reanotacao.csv e regravado antes da analise.

Uso: python analise_reanotacao.py [--sem-gravar]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from caminhos import BASE, DADOS, RESULTADOS

CLASSES = ("Negativo", "Neutro", "Positivo")
NUMEROS = {"1": "Negativo", "2": "Neutro", "3": "Positivo"}
REANOTACAO = DADOS / "reanotacao.csv"
PRIVADO = BASE.parent / "dados-completos" / "reanotacao" / "triagem"
DEVOLVIDAS = PRIVADO / "devolvidas"
N_ANOTADORES = 3
DESEMPATADOR = "R1"
N_BOOT = 2000
SEMENTE = 20261223
GRUPOS = ("TRIAGEM", "CONTROLE", "NEG_INFANTIL")


def normal(texto: object) -> str:
    return " ".join(str(texto or "").split())


def rotulo(valor: object) -> str:
    """Nome da classe a partir do que foi digitado: nome (qualquer caixa) ou 1, 2, 3."""
    t = normal(valor)
    t = t[:-2] if t.endswith(".0") else t
    return NUMEROS.get(t, t.capitalize())


def le_csv(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def le_planilha(arq: Path, chave: dict[int, dict], aceitas: dict[int, str], erros: list[str]) -> dict[int, str]:
    """Rotulos de uma planilha, conferidos item a item contra a chave."""
    from openpyxl import load_workbook

    rot: dict[int, str] = {}
    vazios = 0
    for item, frase, valor in load_workbook(arq, data_only=True)["Frases"].iter_rows(min_row=2, max_col=3, values_only=True):
        if item is None:
            continue
        item = int(float(item))
        if item not in chave:
            erros.append(f"{arq.name}: item {item} nao existe na chave")
            continue
        if normal(frase) != normal(chave[item]["FRASE"]) and normal(frase) != aceitas.get(item):
            erros.append(f"{arq.name}: item {item} com frase diferente da enviada (linha editada ou reordenada?)")
            continue
        r = rotulo(valor)
        if not r:
            vazios += 1
        elif r not in CLASSES:
            erros.append(f"{arq.name}: item {item} com rotulo invalido {valor!r}")
        else:
            rot[item] = r
    if vazios:
        erros.append(f"{arq.name}: {vazios} frases sem rotulo")
    if len(rot) + vazios != len(chave):
        erros.append(f"{arq.name}: {len(rot) + vazios} itens lidos, esperados {len(chave)}")
    return rot


def le_devolvidas() -> list[dict]:
    """Junta as planilhas devolvidas numa linha por frase, na ordem do ITEM."""
    chave = {int(r["ITEM"]): r for r in le_csv(PRIVADO / "chave-parte1.csv")}
    correcoes = le_csv(PRIVADO / "correcoes.csv") if (PRIVADO / "correcoes.csv").exists() else []
    erros: list[str] = []
    votos: dict[int, dict[int, str]] = {}
    for j in range(1, N_ANOTADORES + 1):
        arq = DEVOLVIDAS / f"anotador-{j}-parte1.xlsx"
        if not arq.exists():
            erros.append(f"falta {arq.name}")
            continue
        aceitas = {int(c["ITEM"]): normal(c["frase_na_planilha"]) for c in correcoes if int(c["planilha"]) == j}
        votos[j] = le_planilha(arq, chave, aceitas, erros)

    desempate: dict[int, str] = {}
    arq = DEVOLVIDAS / "desempate-anotador-1.xlsx"
    if arq.exists():
        mapa = {int(r["ITEM_DESEMPATE"]): int(r["ITEM"]) for r in le_csv(PRIVADO / "chave-desempate.csv")}
        chave_d = {k: chave[v] for k, v in mapa.items()}
        desempate = {mapa[k]: v for k, v in le_planilha(arq, chave_d, {}, erros).items()}
    if erros:
        sys.exit("planilhas devolvidas com problema:\n  " + "\n  ".join(erros))

    linhas = []
    for item in sorted(chave):
        c = chave[item]
        linha = {k: c[k] for k in ("ITEM", "VIDEO", "CATEGORIA", "FRASE", *GRUPOS)}
        linha["AS_ANTERIOR"] = c["AS"]
        for j in sorted(votos):
            linha[f"R{j}"] = votos[j][item]
        linha["DESEMPATE"] = desempate.get(item, "")
        linhas.append(linha)
    return linhas


def kappa_cohen(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == k) * np.mean(b == k) for k in range(len(CLASSES))))
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def kappa_fleiss(m: np.ndarray) -> float:
    """m: frases x anotadores, com o indice da classe."""
    n, r = m.shape
    cont = np.stack([(m == k).sum(axis=1) for k in range(len(CLASSES))], axis=1)
    p_item = ((cont**2).sum(axis=1) - r) / (r * (r - 1))
    p_classe = cont.sum(axis=0) / (n * r)
    pe = float((p_classe**2).sum())
    return float("nan") if pe >= 1 else (float(p_item.mean()) - pe) / (1 - pe)


def maioria(m: np.ndarray) -> np.ndarray:
    """Classe com mais votos em cada frase; -1 quando ha empate."""
    cont = np.stack([(m == k).sum(axis=1) for k in range(len(CLASSES))], axis=1)
    ordenado = np.sort(cont, axis=1)
    return np.where(ordenado[:, -1] > ordenado[:, -2], cont.argmax(axis=1), -1)


def concordancia(m: np.ndarray, ouro: np.ndarray) -> dict[str, float]:
    """Medidas escalares de um conjunto de frases (m: frases x anotadores; ouro: AS)."""
    r = m.shape[1]
    res: dict[str, float] = {}
    pares = list(itertools.combinations(range(r), 2))
    for i, j in pares:
        res[f"kappa_R{i + 1}_R{j + 1}"] = kappa_cohen(m[:, i], m[:, j])
        res[f"acordo_R{i + 1}_R{j + 1}"] = float(np.mean(m[:, i] == m[:, j]))
    res["acordo_pares_medio"] = float(np.mean([res[f"acordo_R{i + 1}_R{j + 1}"] for i, j in pares]))
    res["kappa_pares_medio"] = float(np.mean([res[f"kappa_R{i + 1}_R{j + 1}"] for i, j in pares]))
    res["kappa_fleiss"] = kappa_fleiss(m)
    res["todos_iguais"] = float(np.mean((m == m[:, :1]).all(axis=1)))
    res["sem_maioria"] = float(np.mean(maioria(m) < 0))
    for i in range(r):
        res[f"acordo_R{i + 1}_AS"] = float(np.mean(m[:, i] == ouro))
    return res


def taxa_troca(novo: np.ndarray, ouro: np.ndarray) -> dict[str, float]:
    """Fracao de frases cujo rotulo novo difere do AS; frases ainda sem rotulo novo ficam fora."""
    ok = novo >= 0
    return {"taxa_troca": float(np.mean(novo[ok] != ouro[ok])) if ok.any() else float("nan")}


def com_intervalo(funcao, args: tuple, estratos: np.ndarray, rng: np.random.Generator) -> dict:
    """Valor de cada medida e intervalo de 95% por bootstrap dentro de cada estrato."""
    ponto = funcao(*args)
    grupos = [np.flatnonzero(estratos == e) for e in np.unique(estratos)]
    amostras: dict[str, list[float]] = {k: [] for k in ponto}
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in grupos])
        for k, v in funcao(*(a[idx] for a in args)).items():
            amostras[k].append(v)
    res = {}
    for k, v in ponto.items():
        validos = [x for x in amostras[k] if not np.isnan(x)]
        lo, hi = np.percentile(validos, [2.5, 97.5]) if validos else (float("nan"), float("nan"))
        res[k] = {"valor": v, "ic95": [float(lo), float(hi)]}
    return res


def contagem(novo: np.ndarray, ouro: np.ndarray) -> dict:
    ok = novo >= 0
    return {"n": int(len(novo)), "sem_rotulo_novo": int((~ok).sum()), "trocados": int((novo[ok] != ouro[ok]).sum())}


def analisa(linhas: list[dict]) -> dict:
    indice = {c: i for i, c in enumerate(CLASSES)}
    cols = [f"R{j}" for j in range(1, N_ANOTADORES + 1)]
    m = np.array([[indice[r[c]] for c in cols] for r in linhas])
    ouro = np.array([indice[r["AS_ANTERIOR"]] for r in linhas])
    cat = np.array([r["CATEGORIA"] for r in linhas])
    grupo = {g: np.array([r[g] == "1" for r in linhas]) for g in GRUPOS}
    maj = maioria(m)
    desemp = np.array([indice.get(r["DESEMPATE"], -1) for r in linhas])
    empate = maj < 0
    novo = np.where(empate, desemp, maj)
    rng = np.random.default_rng(SEMENTE)

    res: dict = {
        "n_frases": len(linhas),
        "n_anotadores": N_ANOTADORES,
        "desempatador": DESEMPATADOR,
        "n_bootstrap": N_BOOT,
        "grupos": {g: int(s.sum()) for g, s in grupo.items()},
        "rotulos_corpus": {c: int((ouro == i).sum()) for c, i in indice.items()},
        "votos": {col: {c: int((m[:, j] == i).sum()) for c, i in indice.items()} for j, col in enumerate(cols)},
        "votacao": {
            "unanimes": int((m == m[:, :1]).all(axis=1).sum()),
            "dois_a_um": int(((maj >= 0) & ~(m == m[:, :1]).all(axis=1)).sum()),
            "sem_maioria": int(empate.sum()),
            "desempatadas": int((empate & (desemp >= 0)).sum()),
        },
        "rotulos_novos": {c: int((novo == i).sum()) for c, i in indice.items()},
        "transicoes": {a: {b: int(((ouro == i) & (novo == k)).sum()) for b, k in indice.items()} for a, i in indice.items()},
    }

    s = grupo["CONTROLE"]
    res["controle"] = {
        "n": int(s.sum()),
        "geral": com_intervalo(concordancia, (m[s], ouro[s]), cat[s], rng),
        "por_categoria": {c: {"n": int((s & (cat == c)).sum()),
                              **com_intervalo(concordancia, (m[s & (cat == c)], ouro[s & (cat == c)]), cat[s & (cat == c)], rng)}
                          for c in sorted(set(cat[s]))},
    }

    # Erro que escapou a triagem: controle nao marcado, por categoria (amostra estratificada:
    # o valor geral descreve a amostra, nao o corpus).
    e = s & ~grupo["TRIAGEM"]
    res["escapou_triagem"] = {
        "geral": {**contagem(novo[e], ouro[e]), **com_intervalo(taxa_troca, (novo[e], ouro[e]), cat[e], rng)},
        "por_categoria": {c: {**contagem(novo[e & (cat == c)], ouro[e & (cat == c)]),
                              **com_intervalo(taxa_troca, (novo[e & (cat == c)], ouro[e & (cat == c)]), cat[e & (cat == c)], rng)}
                          for c in sorted(set(cat[e]))},
    }

    t = grupo["TRIAGEM"]
    res["marcadas_triagem"] = {
        "geral": contagem(novo[t], ouro[t]),
        "por_categoria": {c: contagem(novo[t & (cat == c)], ouro[t & (cat == c)]) for c in sorted(set(cat[t]))},
        "controle_marcadas": contagem(novo[s & t], ouro[s & t]),
    }

    n = grupo["NEG_INFANTIL"]
    res["negativas_infantis"] = {
        "n": int(n.sum()),
        "rotulo_novo": {c: int((novo[n] == i).sum()) for c, i in indice.items()},
        "sem_rotulo_novo": int((novo[n] < 0).sum()),
    }
    res["todas"] = contagem(novo, ouro)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-gravar", action="store_true", help="so confere e mostra; nao grava nada")
    args = ap.parse_args()

    if DEVOLVIDAS.is_dir() and any(DEVOLVIDAS.glob("anotador-*-parte1.xlsx")):
        linhas = le_devolvidas()
        if not args.sem_gravar:
            with open(REANOTACAO, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, list(linhas[0]), delimiter=";")
                w.writeheader()
                w.writerows(linhas)
            print("gravado", REANOTACAO)
    elif REANOTACAO.exists():
        linhas = le_csv(REANOTACAO)
    else:
        sys.exit(f"nao ha planilhas em {DEVOLVIDAS} nem {REANOTACAO}")

    res = analisa(linhas)
    v = res["votacao"]
    print(f"{res['n_frases']} frases: {v['unanimes']} unanimes, {v['dois_a_um']} por 2 a 1, "
          f"{v['sem_maioria']} sem maioria ({v['desempatadas']} desempatadas)")
    g = res["controle"]["geral"]
    print(f"controle ({res['controle']['n']} frases):")
    for k in ("kappa_fleiss", "kappa_pares_medio", "acordo_pares_medio"):
        print(f"  {k}: {g[k]['valor']:.3f}  IC95 [{g[k]['ic95'][0]:.3f}, {g[k]['ic95'][1]:.3f}]")
    for c, d in res["controle"]["por_categoria"].items():
        print(f"  {c} (n={d['n']}): Fleiss {d['kappa_fleiss']['valor']:.3f}, acordo {d['acordo_pares_medio']['valor']:.3f}")
    print("escapou a triagem:")
    for c, d in res["escapou_triagem"]["por_categoria"].items():
        print(f"  {c}: {d['trocados']}/{d['n'] - d['sem_rotulo_novo']} trocados"
              f" ({d['taxa_troca']['valor']:.1%}), {d['sem_rotulo_novo']} aguardando desempate")
    print("marcadas pela triagem:", res["marcadas_triagem"]["geral"])
    print("negativas infantis:", res["negativas_infantis"])
    if not args.sem_gravar:
        RESULTADOS.mkdir(parents=True, exist_ok=True)
        (RESULTADOS / "reanotacao.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("gravado", RESULTADOS / "reanotacao.json")


if __name__ == "__main__":
    main()
