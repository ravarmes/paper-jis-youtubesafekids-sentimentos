"""Figuras da interface, com predicoes REAIS do classificador auditado.

Nao sao capturas de tela: sao desenhos que aplicam as formulas do artigo as predicoes que
modelos treinados sem o video (esquema por video do protocolo G) deram as frases anotadas dele.
A probabilidade do video e a media das de suas frases, como na analise por video da RQ2.

    A = P(Pos) + 0.5 P(Neu)
    S = 0.10 + 0.20 (1 - C)   se a classe e Negativo
        0.70 + 0.15 A         caso contrario

Escolha dos videos, por regra e nao a mao:
  "Bob Esponja"  os quatro videos da serie que ha no corpus;
  "South Park"   dos 16, ordenados por P(Negativo), os de posicao 1, 6, 11 e 16;
  cartao         entre os videos rebaixados com 6 frases ou mais, o de decisao mais apertada.

Os titulos sao os dos videos, encurtados e, na versao em ingles, traduzidos. Nenhuma miniatura e
usada: sao imagens de terceiros.

Saidas (ingles e portugues):
  figuras/fig-ilustracao-listagem.pdf   as duas listagens reordenadas
  figuras/fig-cartao-proposto.pdf       o mesmo video no cartao atual e no proposto (D1--D3)
"""

from __future__ import annotations

import csv
import textwrap

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType: o PDF nao leva fonte Type 3
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import metricas as M
from caminhos import CORPUS, FIGURAS, FIGURAS_PT, RESULTADOS, prepara_saidas

MIN_FRASES = 6
CLASSES = ["Neg", "Neu", "Pos"]
COR = {"Neg": "#c62f26", "Neu": "#b98900", "Pos": "#1a7f45"}
# titulo no corpus -> (portugues encurtado, ingles). Faltando um, o script para.
TITULOS = {
    "v090": ("Bob Esponja estiloso por 60 minutos seguidos", "Stylish SpongeBob for 60 minutes straight"),
    "v064": ("Os momentos mais engraçados dos novos episódios", "The funniest moments of the new episodes"),
    "v145": ("Bob Esponja cozinha tudo, menos hambúrguer de siri", "SpongeBob cooks everything except Krabby Patties"),
    "v224": ("Cenas do hambúrguer de siri, parte 2", "Krabby Patty scenes, part 2"),
    "v006": ("A verdadeira inspiração por trás do Butters", "The true inspiration behind Butters"),
    "v148": ("Cartman descobre a síndrome de Tourette", "Cartman discovers Tourette syndrome"),
    "v108": ("Stan e Kyle, a melhor dupla de South Park", "Stan and Kyle, the best duo in South Park"),
    "v172": ("South Park FBF: O poder do peido", "South Park FBF: The power of the fart"),
    "v112": ("South Park sem contexto", "South Park without context"),
    "v027": ("South Park fora de contexto", "South Park out of context"),
    "v039": ("A nuvenzinha triste", "The sad little cloud"),
    "v123": ("South Park: A fenda que abunda a força, início", "South Park: The Fractured but Whole, beginning"),
    "v111": ("South Park: A fenda que abunda a força, final", "South Park: The Fractured but Whole, ending"),
    "v114": ("Wendy sendo xingada por 2 minutos", "Wendy being insulted for 2 minutes"),
    "v209": ("South Park FBF: Padre tarado", "South Park FBF: The perverted priest"),
    "v071": ("Tente não rir: Os Simpsons", "Try not to laugh: The Simpsons"),
}
TXT = {
    "en": {"consulta": "Query", "rebaixado": "demoted", "pos": "position", "atual": "Current card",
           "proposto": "Proposed card", "sinal": "Emotionally negative passages", "faixa": "Suitability of tone: medium",
           "confira": "Check this: close decision", "nota": "Moved down because of its tone.\nOther risks were not checked.",
           "niveis": ("low", "medium", "high")},
    "pt": {"consulta": "Consulta", "rebaixado": "rebaixado", "pos": "posição", "atual": "Cartão atual",
           "proposto": "Cartão proposto", "sinal": "Passagens emocionalmente negativas", "faixa": "Adequação do tom: média",
           "confira": "Confira este: decisão apertada", "nota": "Rebaixado por causa do tom.\nOutros riscos não foram verificados.",
           "niveis": ("baixa", "média", "alta")},
}


def videos() -> list[dict]:
    d = np.load(RESULTADOS / "logits_agrupado.npz", allow_pickle=True)
    p, gv = M.softmax(d["logits__video"]), d["grupo_video"]
    out = []
    for v in np.unique(gv):
        i = np.where(gv == v)[0]
        out.append({"video": str(v), "franquia": str(d["franquia"][i][0]), "n": len(i), "p": p[i].mean(0)})
    return out


def sinais(p) -> dict:
    c = int(np.argmax(p))
    conf, a = float(p[c]), float(p[2] + 0.5 * p[1])
    return {"classe": CLASSES[c], "C": conf, "A": a, "S": 0.10 + 0.20 * (1 - conf) if c == 0 else 0.70 + 0.15 * a,
            "dist": abs(float(p[0] - max(p[1], p[2])))}


def escolhe() -> tuple[dict, dict]:
    vs = videos()
    bob = [v for v in vs if v["franquia"] == "Bob Esponja"]
    sp = sorted((v for v in vs if v["franquia"] == "South Park"), key=lambda v: v["p"][0])
    assert len(bob) == 4 and len(sp) == 16, (len(bob), len(sp))
    consultas = {"Bob Esponja": bob, "South Park": [sp[k] for k in (0, 5, 10, 15)]}
    reb = [v for v in vs if sinais(v["p"])["classe"] == "Neg" and v["n"] >= MIN_FRASES]
    return consultas, min(reb, key=lambda v: sinais(v["p"])["dist"])


def fmt(x, casas, idioma):
    s = f"{x:.{casas}f}"
    return s.replace(".", ",") if idioma == "pt" else s


def pct_interface(a: float) -> int:
    """Como o frontend arredonda (Math.round): meio para cima, nao o arredondamento bancario."""
    return int(100 * a + 0.5)


def caixa(ax, x, y, w, h, ec="0.62", lw=0.9, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", fc=fc, ec=ec, lw=lw))


def selo(ax, x, y, w, h, texto, cor, tam=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.008", fc=cor, ec="none"))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=tam, color="white", weight="bold")


def titulo(v, idioma, largura):
    t = TITULOS[v["video"]][0 if idioma == "pt" else 1]
    return "\n".join(textwrap.wrap(t, largura)[:3])


def figura_listagem(consultas, idioma):
    T = TXT[idioma]
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    ax.set_xlim(-0.006, 1.006), ax.set_ylim(0, 1), ax.axis("off")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.01)
    w, gap, h = 0.235, 0.02, 0.375
    for k, (consulta, vs) in enumerate(consultas.items()):
        y0 = 0.53 - 0.515 * k
        ax.text(0, y0 + h + 0.045, f"{T['consulta']}: “{consulta}”", fontsize=8, weight="bold", va="center")
        for j, v in enumerate(sorted(vs, key=lambda v: -sinais(v["p"])["S"])):
            s, x = sinais(v["p"]), j * (w + gap)
            caixa(ax, x, y0, w, h)
            ax.add_patch(Rectangle((x - 0.003, y0 + 0.004), 0.007, h - 0.008, fc=COR[s["classe"]], ec="none", zorder=3))
            ax.text(x + 0.016, y0 + h - 0.022, titulo(v, idioma, 27), fontsize=6.6, weight="bold", va="top", linespacing=1.15)
            selo(ax, x + 0.016, y0 + 0.135, 0.092, 0.07, f"Score: {pct_interface(s['A'])}%", COR[s["classe"]])
            if s["classe"] == "Neg":
                ax.text(x + w - 0.01, y0 + 0.17, T["rebaixado"], ha="right", va="center", fontsize=6.4, color=COR["Neg"], style="italic")
            p = " / ".join(fmt(q, 2, idioma) for q in v["p"])
            ax.text(x + 0.016, y0 + 0.085, f"P(Neg, Neu, Pos) = {p}", fontsize=5.8, color="0.2", va="center")
            ax.text(x + 0.016, y0 + 0.033, f"C = {fmt(s['C'], 2, idioma)}   A = {fmt(s['A'], 2, idioma)}   S = {fmt(s['S'], 3, idioma)}",
                    fontsize=5.8, color="0.2", va="center")
    fig.savefig((FIGURAS_PT if idioma == "pt" else FIGURAS) / "fig-ilustracao-listagem.pdf")
    plt.close(fig)


def figura_cartao(v, idioma):
    T, s = TXT[idioma], sinais(v["p"])
    assert s["classe"] == "Neg"
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.01)
    y0, h = 0.02, 0.86
    nome = titulo(v, idioma, 22)
    for x, w, t in ((0.01, 0.37, T["atual"]), (0.41, 0.58, T["proposto"])):
        ax.text(x + w / 2, 0.945, t, ha="center", va="center", fontsize=7.6, weight="bold")
        caixa(ax, x, y0, w, h, ec=COR["Neg"], lw=1.1)
    ax.text(0.035, y0 + h - 0.05, nome, fontsize=6.8, weight="bold", va="top", linespacing=1.15)
    selo(ax, 0.035, 0.40, 0.21, 0.115, f"Score: {pct_interface(s['A'])}%", COR["Neg"])
    x = 0.435
    ax.text(x, y0 + h - 0.05, titulo(v, idioma, 34), fontsize=6.8, weight="bold", va="top", linespacing=1.15)
    nivel = T["niveis"][0 if s["A"] < 1 / 3 else 1 if s["A"] < 2 / 3 else 2]
    faixa = T["faixa"].rsplit(":", 1)[0] + ": " + nivel
    for rot, y, txt, cor, peso in (("D1", 0.60, T["sinal"], COR["Neg"], "bold"), ("D2", 0.48, faixa, "0.15", "normal"),
                                   ("D3", 0.36, T["confira"], "#8a4b00", "bold")):
        ax.text(x, y, txt, fontsize=6.0, color=cor, weight=peso, va="center")
        ax.text(0.972, y, rot, ha="right", va="center", fontsize=5.4, weight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="0.3", ec="none"))
    ax.text(x, 0.165, T["nota"], fontsize=5.8, color="0.3", style="italic", va="center", linespacing=1.2)
    fig.savefig((FIGURAS_PT if idioma == "pt" else FIGURAS) / "fig-cartao-proposto.pdf")
    plt.close(fig)


def main():
    prepara_saidas()
    consultas, apertado = escolhe()
    orig = {}
    with open(CORPUS, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            orig.setdefault(r["VIDEO"].strip(), r["TITULO"].strip())
    for c, vs in [*consultas.items(), ("cartao", [apertado])]:
        for v in vs:
            s = sinais(v["p"])
            print(f"{c:12s} {v['video']} n={v['n']:2d} {s['classe']} C={s['C']:.2f} A={s['A']:.2f} S={s['S']:.3f} dist={s['dist']:.3f} {orig[v['video']]}")
            assert v["video"] in TITULOS, f"falta a traducao do titulo de {v['video']}"
    for idioma in ("en", "pt"):
        figura_listagem(consultas, idioma)
        figura_cartao(apertado, idioma)


if __name__ == "__main__":
    main()
