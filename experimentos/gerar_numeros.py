"""JSON de resultados -> numeros.tex e tabelas/*.tex, em ingles e em portugues.

Nenhum numero do manuscrito e digitado: todos saem daqui. Para corrigir um valor no
texto, corrige-se o script que o produz, roda-se de novo e recompila-se.

Dois alvos, com os MESMOS numeros:
  en  latex/numeros.tex, latex/tabelas/   -- o manuscrito submetido
  pt  latex/pt/numeros.tex, latex/pt/tabelas/  -- versao para conferencia do autor

Formatacao. Ingles: ponto decimal, virgula de milhar, intervalos "[a, b]". Portugues:
virgula decimal, ponto de milhar, intervalos "[a; b]" (a virgula ja e o separador
decimal). F1, acuracia, recall e ECE em porcentagem com uma casa; Brier, NLL e AUROC em
fracao com tres casas; temperatura com duas. Cada legenda e cabecalho vem em par
tr(ingles, portugues), no lugar onde e usado.

Uso: python gerar_numeros.py   (depois de todas as analises)
"""

from __future__ import annotations

import json
import time

from caminhos import LATEX, LATEX_PT, RESULTADOS, TABELAS, TABELAS_PT, prepara_saidas

IDIOMA = "en"  # trocado por main() a cada passada


def tr(en: str, pt: str) -> str:
    return pt if IDIOMA == "pt" else en


def CAT(c):
    return {
        "adulta": tr("Adult animation", "Animação adulta"),
        "classica": tr("Classic slapstick", "Desenho clássico"),
        "narrativa": tr("Children's entertainment", "Entretenimento infantil"),
        "educativa": tr("Children's educational", "Educativo infantil"),
    }[c]


def ESQ(e):
    return {
        "frase": tr("By sentence", "Por frase"),
        "video": tr("By video", "Por vídeo"),
        "serie": tr("By series", "Por série"),
    }[e]


def VAR(v):
    return {
        "limpo": tr("Curated sentence (reference)", "Frase revisada (referência)"),
        "legenda": tr("Caption format", "Formato de legenda"),
        "legenda+pal10": tr("Caption + 10\\% words dropped", "Legenda + 10\\% das palavras perdidas"),
        "legenda+pal20": tr("Caption + 20\\% words dropped", "Legenda + 20\\% das palavras perdidas"),
        "legenda+let05": tr("Caption + 5\\% letters corrupted", "Legenda + 5\\% das letras corrompidas"),
        "legenda+let10": tr("Caption + 10\\% letters corrupted", "Legenda + 10\\% das letras corrompidas"),
    }[v]


def SINAL(s):
    return {
        "confianca": tr("Confidence", "Confiança"),
        "margem": tr("Margin", "Margem"),
        "entropia": tr("Entropy", "Entropia"),
        "desacordo": tr("Ensemble disagreement", "Desacordo do ensemble"),
        "meio": tr("$P(\\text{Neg})$ near $\\frac12$", "$P(\\text{Neg})$ perto de $\\frac12$"),
        "decisao": tr("Distance to demotion decision", "Distância à decisão de rebaixar"),
    }[s]


# ------------------------------------------------------------------- formatacao


def dec(x: float, casas: int) -> str:
    s = f"{x:,.{casas}f}"
    if IDIOMA == "pt":
        s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return s


def pct(x, casas=1):
    return "--" if x is None else f"{dec(100 * x, casas)}\\%"


def pnum(x, casas=1):
    """Porcentagem sem o sinal, para tabelas com a unidade no cabecalho."""
    return "--" if x is None else dec(100 * x, casas)


def num(x, casas=3):
    return "--" if x is None else dec(x, casas)


def inteiro(n):
    return dec(int(n), 0)


def ic(par, casas=1):
    sep = "; " if IDIOMA == "pt" else ", "
    return f"[{dec(100 * par[0], casas)}{sep}{dec(100 * par[1], casas)}]"


class Macros:
    def __init__(self):
        self.linhas = []
        self.nomes = set()

    def __call__(self, nome, valor):
        assert nome.isalpha(), nome
        assert nome not in self.nomes, f"macro repetida: {nome}"
        self.nomes.add(nome)
        self.linhas.append(f"\\newcommand{{\\{nome}}}{{{valor}}}")


def carrega(nome):
    caminho = RESULTADOS / nome
    return json.load(open(caminho, encoding="utf-8")) if caminho.exists() else None


def letras(s: str) -> str:
    """Nome de macro so com letras: 'legenda+pal10' -> 'LegendaPaldez'."""
    trad = {"05": "Cinco", "10": "Dez", "20": "Vinte"}
    for k, v in trad.items():
        s = s.replace(k, v)
    return "".join(p.capitalize() for p in s.replace("+", " ").replace("_", " ").replace("-", " ").split())


def grava_tabela(nome: str, linhas: list[str]) -> None:
    destino = (TABELAS_PT if IDIOMA == "pt" else TABELAS) / nome
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


CABECALHO = "% GERADO por src/experimentos/gerar_numeros.py -- nao editar a mao."


# ------------------------------------------------------------------- corpus


def macros_corpus(m: Macros, corpus: dict) -> None:
    m("corpusTotal", inteiro(corpus["total"]))
    m("corpusTitulos", inteiro(corpus["n_titulos"]))
    m("corpusFranquias", inteiro(corpus["n_franquias"]))
    m("corpusVideos", inteiro(corpus["n_videos"]))
    rc = corpus["rotulos_por_categoria"]
    total_neg = sum(v.get("Negativo", 0) for v in rc.values())
    for c, v in rc.items():
        nome = letras(c)
        n = sum(v.values())
        m(f"cat{nome}N", inteiro(n))
        m(f"cat{nome}Neg", inteiro(v.get("Negativo", 0)))
        m(f"cat{nome}NegPct", pct(v.get("Negativo", 0) / n))
    adulto_classico = rc["adulta"].get("Negativo", 0) + rc["classica"].get("Negativo", 0)
    m("negTotal", inteiro(total_neg))
    m("negAdultoClassicoPct", pct(adulto_classico / total_neg))
    infantil_neg = rc["narrativa"].get("Negativo", 0) + rc["educativa"].get("Negativo", 0)
    infantil_n = sum(rc["narrativa"].values()) + sum(rc["educativa"].values())
    m("negInfantilN", inteiro(infantil_neg))
    m("infantilN", inteiro(infantil_n))
    m("negInfantilPct", pct(infantil_neg / infantil_n))
    # revisao dos rotulos: rotulo anterior guardado em AS_ANTERIOR
    rev = corpus.get("revisao_rotulos")
    if rev:
        m("corpusTrocados", inteiro(rev["trocados"]))
        m("corpusTrocadosPct", pct(rev["trocados"] / corpus["total"]))
        ant = rev["anteriores_por_categoria"]
        m("negInfantilAnteriorN", inteiro(ant["narrativa"].get("Negativo", 0) + ant["educativa"].get("Negativo", 0)))
        for c, v in ant.items():
            m(f"cat{letras(c)}NegAnterior", inteiro(v.get("Negativo", 0)))

    # Tabela 1: categoria x rotulo
    lin = [
        CABECALHO,
        "\\begin{table}[!t]",
        "\\caption{"
        + tr(
            "Composition of the corpus by content category, with the human label distribution."
            " Category is derived from the video title by explicit rules (\\texttt{fontes.py}).",
            "Composição do corpus por categoria de conteúdo, com a distribuição dos rótulos"
            " humanos. A categoria é derivada do título do vídeo por regras explícitas"
            " (\\texttt{fontes.py}).",
        )
        + "}\\label{tab:corpus}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\hline\\hline",
        tr("Category & Sentences & Negative & Neutral & Positive \\\\", "Categoria & Frases & Negativo & Neutro & Positivo \\\\"),
        "\\hline",
    ]
    for c in ("adulta", "classica", "narrativa", "educativa"):
        v = rc[c]
        lin.append(f"{CAT(c)} & {inteiro(sum(v.values()))} & {inteiro(v.get('Negativo', 0))} & {inteiro(v.get('Neutro', 0))} & {inteiro(v.get('Positivo', 0))} \\\\")
    soma = {r: sum(v.get(r, 0) for v in rc.values()) for r in ("Negativo", "Neutro", "Positivo")}
    lin += [
        "\\hline",
        f"Total & {inteiro(corpus['total'])} & {inteiro(soma['Negativo'])} & {inteiro(soma['Neutro'])} & {inteiro(soma['Positivo'])} \\\\",
        "\\hline\\hline", "\\end{tabular}", "\\end{table}",
    ]
    grava_tabela("tab-corpus.tex", lin)


# ------------------------------------------------------------ revisao dos rotulos


def icnum(par, casas=2):
    sep = "; " if IDIOMA == "pt" else ", "
    return f"[{dec(par[0], casas)}{sep}{dec(par[1], casas)}]"


def macros_reanotacao(m: Macros, r: dict, rev: dict | None) -> None:
    """Revisao cega dos rotulos (analise_reanotacao.py) e mudancas no corpus (aplica_no_corpus.py)."""
    g = r["grupos"]
    m("reanN", inteiro(r["n_frases"]))
    m("reanTriagemN", inteiro(g["TRIAGEM"]))
    m("reanControleN", inteiro(g["CONTROLE"]))
    m("reanNegInfN", inteiro(g["NEG_INFANTIL"]))
    v = r["votacao"]
    m("reanUnanimes", inteiro(v["unanimes"]))
    m("reanDoisUm", inteiro(v["dois_a_um"]))
    m("reanSemMaioria", inteiro(v["sem_maioria"]))
    ctl = r["controle"]
    porcat = ctl["por_categoria"]
    m("reanControleCatMax", inteiro(max(d["n"] for d in porcat.values())))
    m("reanControleClassica", inteiro(porcat["classica"]["n"]))
    k = ctl["geral"]
    m("reanKappa", num(k["kappa_fleiss"]["valor"], 2))
    m("reanKappaIC", icnum(k["kappa_fleiss"]["ic95"]))
    m("reanKappaUmDois", num(k["kappa_R1_R2"]["valor"], 2))
    m("reanKappaUmTres", num(k["kappa_R1_R3"]["valor"], 2))
    m("reanKappaDoisTres", num(k["kappa_R2_R3"]["valor"], 2))
    m("reanAcordo", pct(k["acordo_pares_medio"]["valor"]))
    for c, d in porcat.items():
        nome = letras(c)
        m(f"reanKappa{nome}", num(d["kappa_fleiss"]["valor"], 2))
        m(f"reanAcordo{nome}", pct(d["acordo_pares_medio"]["valor"]))
    for c, d in r["escapou_triagem"]["por_categoria"].items():
        nome = letras(c)
        m(f"reanEsc{nome}", pct(d["taxa_troca"]["valor"]))
        m(f"reanEsc{nome}IC", ic(d["taxa_troca"]["ic95"]))
        m(f"reanEsc{nome}N", inteiro(d["trocados"]))
        m(f"reanEsc{nome}Total", inteiro(d["n"] - d["sem_rotulo_novo"]))
    t = r["marcadas_triagem"]["geral"]
    m("reanTriagemTrocados", inteiro(t["trocados"]))
    m("reanTriagemTrocadosPct", pct(t["trocados"] / (t["n"] - t["sem_rotulo_novo"])))
    ni = r["negativas_infantis"]["rotulo_novo"]
    m("reanNegInfMantidas", inteiro(ni["Negativo"]))
    m("reanNegInfNeutro", inteiro(ni["Neutro"]))
    m("reanNegInfPositivo", inteiro(ni["Positivo"]))
    if rev:
        m("corpusSubmetidas", inteiro(rev["linhas_submetidas"]))
        m("corpusRetiradas", inteiro(rev["retiradas_expandidas"]))


# ------------------------------------------------------------- generalizacao


def macros_generalizacao(m: Macros, g: dict) -> None:
    for e, b in g["esquemas"].items():
        E = letras(e)
        m(f"gen{E}FUmMacro", pct(b["f1_macro"]))
        m(f"gen{E}FUmMacroIC", ic(b["ic_f1_macro"]))
        m(f"gen{E}RecallNeg", pct(b["recall_neg"]))
        m(f"gen{E}RecallNegIC", ic(b["ic_recall_neg"]))
        m(f"gen{E}FUmNeg", pct(b["f1_neg"]))
        m(f"gen{E}Acuracia", pct(b["acuracia"]))
        m(f"gen{E}Fronteira", pct(b["erro_fronteira"]))
        m(f"gen{E}FUmNeu", pct(b["f1_neu"]))
        m(f"gen{E}FUmPos", pct(b["f1_pos"]))
        for c, v in b["por_categoria"].items():
            C = letras(c)
            m(f"gen{E}{C}PredNeg", pct(v["taxa_pred_neg"]))
            m(f"gen{E}{C}FalsoNeg", pct(v["falso_neg"]))
            m(f"gen{E}{C}FalsoNegN", inteiro(v["n_falso_neg"]))
            if v["recall_neg"] is not None:
                m(f"gen{E}{C}RecallNeg", pct(v["recall_neg"]))
            if v["precisao_neg"] is not None:
                m(f"gen{E}{C}PrecisaoNeg", pct(v["precisao_neg"]))
            m(f"gen{E}{C}NPredNeg", inteiro(v["n_pred_neg"]))
            m(f"gen{E}{C}NAcertoNeg", inteiro(v["n_acerto_neg"]))
            m(f"gen{E}{C}NNeg", inteiro(v["n_neg"]))
            m(f"gen{E}{C}N", inteiro(v["n"]))
        for c, v in g["rebaixamento_videos"][e].items():
            if c.startswith("_"):
                continue
            C = letras(c)
            m(f"vid{E}{C}N", inteiro(v["n_videos"]))
            m(f"vid{E}{C}Oraculo", inteiro(v["rebaixa_oraculo"]))
            m(f"vid{E}{C}Modelo", inteiro(v["rebaixa_modelo"]))
            m(f"vid{E}{C}SoModelo", inteiro(v["rebaixa_modelo_nao_oraculo"]))
            m(f"vid{E}{C}SoOraculo", inteiro(v["oraculo_nao_modelo"]))
            m(f"vid{E}{C}NaoOraculo", inteiro(v["n_videos"] - v["rebaixa_oraculo"]))
        # Agregados do nivel do video: concordancia da decisao com o oraculo e o
        # conteudo infantil (entretenimento + educativo) rebaixado so pelo modelo
        cats = {c: v for c, v in g["rebaixamento_videos"][e].items() if not c.startswith("_")}
        total = sum(v["n_videos"] for v in cats.values())
        discorda = sum(v["rebaixa_modelo_nao_oraculo"] + v["oraculo_nao_modelo"] for v in cats.values())
        infantis = [cats[c] for c in ("narrativa", "educativa")]
        m(f"vid{E}Total", inteiro(total))
        m(f"vid{E}Concorda", inteiro(total - discorda))
        m(f"vid{E}InfantilN", inteiro(sum(v["n_videos"] for v in infantis)))
        m(f"vid{E}InfantilSoModelo", inteiro(sum(v["rebaixa_modelo_nao_oraculo"] for v in infantis)))
    for k, v in g["diferencas"].items():
        K = letras(k.replace("-", " "))
        m(f"dif{K}FUm", dec(100 * v["delta_f1_macro"], 1))
        m(f"dif{K}FUmIC", ic(v["ic"]))
        m(f"dif{K}RecallNeg", dec(100 * v["delta_recall_neg"], 1))
    pr = g["protocolo"]
    m("protGruposVideo", inteiro(pr["n_grupos_video"]))
    m("protGruposSerie", inteiro(pr["n_grupos_serie"]))
    m("protSeriesMulti", inteiro(pr["n_series_multivideo"]))
    m("protFrasesSeriesMulti", inteiro(pr["frases_series_multivideo"]))
    m("protSerieFoldMin", inteiro(pr["serie_fold_min"]))
    m("protSerieFoldMax", inteiro(pr["serie_fold_max"]))
    m("protSerieFoldNegMin", pct(pr["serie_fold_neg_min"], 0))
    m("protSerieFoldNegMax", pct(pr["serie_fold_neg_max"], 0))
    m("protSerieTreinoMin", inteiro(pr["serie_treino_min"]))
    for c, v in g["esquemas"]["video"]["por_categoria"].items():
        m(f"genVideo{letras(c)}TaxaRotuloNeg", pct(v["taxa_rotulo_neg"]))

    # Tabela 2: esquemas
    n_frases = inteiro(g["esquemas"]["frase"]["n"])
    lin = [
        CABECALHO,
        "\\begin{table*}[!t]",
        "\\caption{"
        + tr(
            f"Out-of-fold performance of the same classifier recipe under three partition schemes"
            f" (5 folds, {n_frases} sentences, one model per fold). Values in \\%; brackets are 95\\%"
            " intervals from a bootstrap that resamples videos (series, in the by-series row), not"
            " sentences. ``Boundary errors'' change whether the item is demoted (Negative taken for"
            " non-Negative or the reverse).",
            f"Desempenho fora da amostra da mesma receita de classificador em três esquemas de"
            f" partição (5 folds, {n_frases} frases, um modelo por fold). Valores em \\%; entre"
            " colchetes, intervalos de 95\\% por bootstrap que reamostra vídeos (séries, na linha"
            " por série), e não frases. ``Erros de fronteira'' mudam se o item é rebaixado ou não"
            " (Negativo tomado por não-Negativo ou o inverso).",
        )
        + "}\\label{tab:generalizacao}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\hline\\hline",
        tr(
            "Partition & Macro F1 & Recall Neg. & F1 Neg. & F1 Neu. & F1 Pos. & Boundary err. \\\\",
            "Partição & F1 macro & Recall Neg. & F1 Neg. & F1 Neu. & F1 Pos. & Erro fronteira \\\\",
        ),
        "\\hline",
    ]
    for e in ("frase", "video", "serie"):
        b = g["esquemas"].get(e)
        if not b:
            continue
        lin.append(
            f"{ESQ(e)} & {pnum(b['f1_macro'])} {ic(b['ic_f1_macro'])} & {pnum(b['recall_neg'])} {ic(b['ic_recall_neg'])}"
            f" & {pnum(b['f1_neg'])} & {pnum(b['f1_neu'])} & {pnum(b['f1_pos'])} & {pnum(b['erro_fronteira'])} \\\\"
        )
    lin += ["\\hline\\hline", "\\end{tabular}", "\\end{table*}"]
    grava_tabela("tab-generalizacao.tex", lin)

    # Tabela 3: quem e rebaixado, esquema por video
    e = "video"
    b, rv = g["esquemas"][e], g["rebaixamento_videos"][e]
    lin = [
        CABECALHO,
        "\\begin{table*}[!t]",
        "\\caption{"
        + tr(
            "What the sentiment signal demotes, by content category, under the by-video partition."
            " Sentence level: share of sentences predicted Negative, precision and recall of those"
            " predictions (only where there are at least ten), and share of non-Negative sentences"
            " predicted Negative (undue demotions). Video level: a video is demoted when the mean of"
            " its sentence probabilities favours Negative; the oracle applies the same rule to the"
            " human labels, i.e.\\ it is what a perfect sentiment classifier would demote. Counts are"
            " over the working corpus of \\clsNTrabalho{} sentences (Section~\\ref{sec:protR}), so"
            " they differ slightly from Table~\\ref{tab:corpus}.",
            "O que o sinal de sentimento rebaixa, por categoria de conteúdo, na partição por vídeo."
            " Nível da frase: fração de frases preditas Negativo, precisão e recall dessas predições"
            " (só onde há pelo menos dez) e fração das frases não-Negativas preditas Negativo"
            " (rebaixamentos indevidos). Nível do vídeo: um vídeo é rebaixado quando a média das"
            " probabilidades das suas frases favorece Negativo; o oráculo aplica a mesma regra aos"
            " rótulos humanos, isto é, mostra o que um classificador de sentimento perfeito"
            " rebaixaria. As contagens são sobre o corpus de trabalho de \\clsNTrabalho{} frases"
            " (Seção~\\ref{sec:protR}), por isso diferem um pouco das da Tabela~\\ref{tab:corpus}.",
        )
        + "}\\label{tab:fontes}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\hline\\hline",
        tr(
            " & \\multicolumn{5}{c}{Sentences} & \\multicolumn{4}{c}{Videos} \\\\",
            " & \\multicolumn{5}{c}{Frases} & \\multicolumn{4}{c}{Vídeos} \\\\",
        ),
        tr(
            "Category & $n$ & Pred.\\ Neg. & Prec.\\ Neg. & Recall Neg. & Undue Neg. & $n$ & Oracle demotes & Model demotes & Model only \\\\",
            "Categoria & $n$ & Pred.\\ Neg. & Prec.\\ Neg. & Recall Neg. & Neg.\\ indevido & $n$ & Oráculo rebaixa & Modelo rebaixa & Só o modelo \\\\",
        ),
        "\\hline",
    ]
    for c in ("adulta", "classica", "narrativa", "educativa"):
        v, w = b["por_categoria"][c], rv[c]
        lin.append(
            f"{CAT(c)} & {inteiro(v['n'])} & {pct(v['taxa_pred_neg'])} & {pct(v['precisao_neg'])} & {pct(v['recall_neg'])} & {pct(v['falso_neg'])}"
            f" & {inteiro(w['n_videos'])} & {inteiro(w['rebaixa_oraculo'])} & {inteiro(w['rebaixa_modelo'])} & {inteiro(w['rebaixa_modelo_nao_oraculo'])} \\\\"
        )
    lin += ["\\hline\\hline", "\\end{tabular}", "\\end{table*}"]
    grava_tabela("tab-fontes.tex", lin)


# --------------------------------------------------------------- calibracao


def macros_calibracao(m: Macros, c: dict) -> None:
    r = c["referencia"]
    m("calTemp", num(r["temperatura"], 2))
    m("calNVal", inteiro(r["n_validacao"]))
    m("calNTeste", inteiro(r["n_teste"]))
    m("calNVideosTeste", inteiro(r["n_videos_teste"]))
    m("calTempMudaClasse", inteiro(r["temperatura_muda_classe"]))
    m("calTempMudaRebaixa", inteiro(r["temperatura_muda_rebaixamento"]))
    for fase, F in (("teste_antes", "Antes"), ("teste_depois", "Depois")):
        b = r[fase]
        m(f"cal{F}Acuracia", pct(b["acuracia"]))
        m(f"cal{F}EceTopo", pct(b["ece_topo"]))
        m(f"cal{F}EceNeg", pct(b["ece_neg"]))
        m(f"cal{F}EceAdeq", pct(b["ece_adequacao"]))
        m(f"cal{F}Brier", num(b["brier"]))
        m(f"cal{F}Nll", num(b["nll"]))
        m(f"cal{F}ConfMedia", pct(b["conf_media"]))
        m(f"cal{F}FracAlta", pct(b["frac_conf_alta"]))
        m(f"cal{F}NAlta", inteiro(b["n_conf_alta"]))
        m(f"cal{F}AcAlta", pct(b["acuracia_conf_alta"]))
        m(f"cal{F}AcBaixa", pct(b["acuracia_conf_baixa"]))
    for k, v in r["ic"].items():
        m("calIC" + letras(k), ic(v))
    for e, d in c.get("agrupado", {}).items():
        E = letras(e)
        m(f"calG{E}EceAntes", pct(d["antes"]["ece_topo"]))
        m(f"calG{E}EceDepois", pct(d["depois"]["ece_topo"]))
        m(f"calG{E}EceAdeqAntes", pct(d["antes"]["ece_adequacao"]))
        m(f"calG{E}EceAdeqDepois", pct(d["depois"]["ece_adequacao"]))
        m(f"calG{E}AcAlta", pct(d["antes"]["acuracia_conf_alta"]))
        m(f"calG{E}FracAlta", pct(d["antes"]["frac_conf_alta"]))
        m(f"calG{E}Temp", num(sum(d["temperaturas"]) / len(d["temperaturas"]), 2))
        m(f"calG{E}EceTRef", pct(d["com_t_referencia"]["ece_topo"]))
        m(f"calG{E}EceNegAntes", pct(d["antes"]["ece_neg"]))
        m(f"calG{E}EceNegDepois", pct(d["depois"]["ece_neg"]))
        m(f"calG{E}EceNegTRef", pct(d["com_t_referencia"]["ece_neg"]))
        m(f"calG{E}EceAdeqTRef", pct(d["com_t_referencia"]["ece_adequacao"]))

    lin = [
        CABECALHO,
        "\\begin{table*}[!t]",
        "\\caption{"
        + tr(
            f"Calibration of what the interface displays, before and after temperature scaling."
            f" Reference partition: the five-model ensemble on the {inteiro(r['n_teste'])} held-out"
            " sentences, with $T$ fitted on out-of-fold validation predictions. By-video and"
            " by-series partitions: out-of-fold predictions of single models, with $T$ cross-fitted"
            " on the other folds. ECE values in percentage points (15 bins for confidence and"
            " $P(\\text{Negative})$, 10 for suitability). ``$C\\geq$0.99'' is the share of items"
            " whose predicted class carries a confidence of at least 0.99, and ``Acc.'' the"
            " accuracy among them.",
            f"Calibração do que a interface exibe, antes e depois da escala de temperatura. Partição"
            f" de referência: o ensemble de cinco modelos nas {inteiro(r['n_teste'])} frases do teste"
            " retido, com $T$ ajustada nas predições de validação fora da amostra. Partições por"
            " vídeo e por série: predições fora da amostra de modelos únicos, com $T$ de ajuste"
            " cruzado nos outros folds. ECE em pontos percentuais (15 faixas para a confiança e"
            " $P(\\text{Negativo})$, 10 para a adequação). ``$C\\geq$0,99'' é a fração de itens cuja"
            " classe predita tem confiança de pelo menos 0,99, e ``Acur.'' a acurácia entre eles.",
        )
        + "}\\label{tab:calibracao}",
        "\\centering\\small",
        "\\begin{tabular}{@{}llccccccc@{}}",
        "\\hline\\hline",
        tr(
            "Partition & & ECE conf. & ECE $P(\\text{Neg})$ & ECE suitab. & Brier & NLL & $C\\geq$0.99 & Acc. \\\\",
            "Partição & & ECE conf. & ECE $P(\\text{Neg})$ & ECE adeq. & Brier & NLL & $C\\geq$0,99 & Acur. \\\\",
        ),
        "\\hline",
    ]

    def linha(nome, sub, b):
        return (f"{nome} & {sub} & {pnum(b['ece_topo'])} & {pnum(b['ece_neg'])} & {pnum(b['ece_adequacao'])}"
                f" & {num(b['brier'])} & {num(b['nll'])} & {pct(b['frac_conf_alta'])} & {pct(b['acuracia_conf_alta'])} \\\\")

    bruto = tr("raw", "bruto")
    lin.append(linha(tr("Reference (ensemble)", "Referência (ensemble)"), bruto, r["teste_antes"]))
    lin.append(linha("", f"$T={num(r['temperatura'], 2)}$", r["teste_depois"]))
    for e in ("video", "serie"):
        d = c.get("agrupado", {}).get(e)
        if d:
            lin.append(linha(ESQ(e), bruto, d["antes"]))
            lin.append(linha("", tr("cross-fitted $T$", "$T$ de ajuste cruzado"), d["depois"]))
    lin += ["\\hline\\hline", "\\end{tabular}", "\\end{table*}"]
    grava_tabela("tab-calibracao.tex", lin)


# ---------------------------------------------------------------- deferencia


def macros_deferencia(m: Macros, d: dict) -> None:
    m("defN", inteiro(d["n"]))
    m("defErros", inteiro(d["n_erros"]))
    m("defFronteira", inteiro(d["n_erros_fronteira"]))
    m("defFronteiraNegNao", inteiro(d["erros_fronteira_neg_para_nao"]))
    m("defFronteiraNaoNeg", inteiro(d["erros_fronteira_nao_para_neg"]))
    m("defAcertoDecisao", pct(1 - d["n_erros_fronteira"] / d["n"]))
    m("defRiscoBase", pct(d["risco_sem_deferencia"]))
    m("defRebaixaAbaixoMeio", inteiro(d["rebaixados_com_pneg_abaixo_de_meio"]))
    m("defPNegMin", num(d["pneg_min"], 2))
    m("defPNegMax", num(d["pneg_max"], 2))
    orc = (("0.05", "Cinco"), ("0.10", "Dez"), ("0.20", "Vinte"), ("0.30", "Trinta"))
    for s, v in d["sinais"].items():
        S = letras(s)
        m(f"def{S}AurocErro", num(v["auroc_erro"]))
        m(f"def{S}AurocFronteira", num(v["auroc_fronteira"]))
        m(f"def{S}Aurc", num(v["aurc"]))
        for q, nome in orc:
            m(f"def{S}CapErro{nome}", pct(v["captura_erro"][q]))
            m(f"def{S}CapFronteira{nome}", pct(v["captura_fronteira"][q]))
        # uma marcacao aleatoria captura, em media, exatamente o orcamento
        m(f"def{S}VezesAcasoDez", dec(v["captura_fronteira"]["0.10"] / 0.10, 1))
        m(f"def{S}RiscoNoventa", pct(v["risco_cobertura_90"]))
        m(f"def{S}RiscoOitenta", pct(v["risco_cobertura_80"]))
    for k, v in d["ic_captura_10"].items():
        m(f"defIC{letras(k)}", ic(v))
    for e, b in d.get("agrupado", {}).items():
        E = letras(e)
        m(f"defG{E}Fronteira", inteiro(b["n_erros_fronteira"]))
        for s, v in b["sinais"].items():
            S = letras(s)
            m(f"defG{E}{S}CapFronteiraDez", pct(v["captura_fronteira"]["0.10"]))
            m(f"defG{E}{S}CapFronteiraVinte", pct(v["captura_fronteira"]["0.20"]))
        for k, v in b["ic_captura_10"].items():
            m(f"defG{E}IC{letras(k)}", ic(v))

    ag = d.get("agrupado", {})
    lin = [
        CABECALHO,
        "\\begin{table*}[!t]",
        "\\caption{"
        + tr(
            f"Uncertainty signals as a basis for flagging items for the caregiver to check."
            f" Reference partition: ensemble with temperature scaling, {inteiro(d['n'])} held-out"
            f" sentences, {inteiro(d['n_erros'])} errors, of which {inteiro(d['n_erros_fronteira'])}"
            " change whether the item is demoted (boundary errors). AUROC of each signal for detecting"
            " an error and a boundary error; AURC is the area under the risk--coverage curve (lower is"
            " better). The next four columns give the share of boundary errors found when 5\\% to 30\\%"
            " of the items are flagged. The last two repeat this share with 10\\% of the items flagged"
            " for unseen videos and series (single models, cross-fitted temperature; no ensemble, hence"
            " no disagreement). On average, a random flag finds a share of the errors equal to the"
            " share of items flagged.",
            f"Sinais de incerteza como base para marcar itens para o responsável conferir. Partição"
            f" de referência: ensemble com escala de temperatura, {inteiro(d['n'])} frases do teste"
            f" retido, {inteiro(d['n_erros'])} erros, dos quais {inteiro(d['n_erros_fronteira'])}"
            " mudam se o item é rebaixado ou não (erros de fronteira). AUROC de cada sinal na detecção"
            " de um erro e de um erro de fronteira; AURC é a área sob a curva risco--cobertura (menor é"
            " melhor). As quatro colunas seguintes dão a parcela dos erros de fronteira encontrada"
            " quando 5\\% a 30\\% dos itens são marcados. As duas últimas repetem essa parcela com 10\\%"
            " dos itens marcados para vídeos e séries não vistos (modelos únicos, temperatura de ajuste"
            " cruzado; sem ensemble, logo sem desacordo). Em média, uma marca aleatória encontra uma"
            " parcela dos erros igual à parcela de itens marcados.",
        )
        + "}\\label{tab:deferencia}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\hline\\hline",
        tr(
            " & \\multicolumn{2}{c}{AUROC} & & \\multicolumn{4}{c}{Boundary errors found (reference)} & \\multicolumn{2}{c}{10\\% flagged, unseen} \\\\",
            " & \\multicolumn{2}{c}{AUROC} & & \\multicolumn{4}{c}{Encontrados (referência)} & \\multicolumn{2}{c}{10\\% marcados, não vistos} \\\\",
        ),
        tr(
            "Signal & Any error & Boundary & AURC & 5\\% & 10\\% & 20\\% & 30\\% & Videos & Series \\\\",
            "Sinal & Qualquer erro & Fronteira & AURC & 5\\% & 10\\% & 20\\% & 30\\% & Vídeos & Séries \\\\",
        ),
        "\\hline",
    ]
    for s in ("confianca", "margem", "entropia", "desacordo", "meio", "decisao"):
        v = d["sinais"][s]
        cf = v["captura_fronteira"]
        gv = ag.get("video", {}).get("sinais", {}).get(s)
        gs = ag.get("serie", {}).get("sinais", {}).get(s)
        lin.append(
            f"{SINAL(s)} & {num(v['auroc_erro'])} & {num(v['auroc_fronteira'])} & {num(v['aurc'])}"
            f" & {pnum(cf['0.05'])} & {pnum(cf['0.10'])} & {pnum(cf['0.20'])} & {pnum(cf['0.30'])}"
            f" & {pnum(gv['captura_fronteira']['0.10']) if gv else '--'} & {pnum(gs['captura_fronteira']['0.10']) if gs else '--'} \\\\"
        )
    lin += ["\\hline\\hline", "\\end{tabular}", "\\end{table*}"]
    grava_tabela("tab-deferencia.tex", lin)


# ------------------------------------------------------------------ robustez


def macros_robustez(m: Macros, r: dict) -> None:
    m("robN", inteiro(r["n"]))
    for v, d in r["variantes"].items():
        V = letras(v)
        m(f"rob{V}FUm", pct(d["f1_macro"]))
        m(f"rob{V}RecallNeg", pct(d["recall_neg"]))
        m(f"rob{V}FUmNeg", pct(d["f1_neg"]))
        m(f"rob{V}Muda", pct(d["mudanca_rebaixamento"]))
        m(f"rob{V}Ece", pct(d["ece_topo"]))
        m(f"rob{V}Conf", pct(d["conf_media"]))
        m(f"rob{V}PrecNeg", pct(d["precisao_neg"]))
        m(f"rob{V}PredNeg", pct(d["taxa_pred_neg"]))
        m(f"rob{V}FUmPos", pct(d["f1_pos"]))
        m(f"rob{V}FUmNeu", pct(d["f1_neu"]))
        m(f"rob{V}Novos", dec(d["rebaixamentos_novos"], 0))
        m(f"rob{V}Perdidos", dec(d["rebaixamentos_perdidos"], 0))
    base = r["variantes"]["limpo"]
    for v, d in r["variantes"].items():
        if v == "limpo":
            continue
        m(f"rob{letras(v)}QuedaFUm", dec(100 * (base["f1_macro"] - d["f1_macro"]), 1))
        m(f"rob{letras(v)}QuedaRecallNeg", dec(100 * (base["recall_neg"] - d["recall_neg"]), 1))

    lin = [
        CABECALHO,
        "\\begin{table*}[!t]",
        "\\caption{"
        + tr(
            "Ensemble behaviour when the held-out sentences arrive in degraded forms (mean over three"
            " noise seeds; sample standard deviation in parentheses where noise is random)."
            " Decisions are those of the ensemble as evaluated, without temperature. ``Pred.\\ Neg.''"
            " is the share of sentences predicted Negative, i.e.\\ demoted. ``Flips'' is the share of"
            " sentences whose demote/keep decision differs from the decision on the curated sentence,"
            " and ``new/lost'' counts the flips that create and that remove a demotion. ECE and mean"
            " confidence use the temperature fitted on curated validation sentences. Values in \\%"
            " except counts.",
            "Comportamento do ensemble quando as frases do teste retido chegam degradadas (média sobre"
            " três sementes de ruído; desvio-padrão amostral entre parênteses onde o ruído é"
            " aleatório). As decisões são as do ensemble como avaliado, sem temperatura. ``Pred.\\"
            " Neg.'' é a fração de frases preditas Negativo, isto é, rebaixadas. ``Mudanças'' é a"
            " fração de frases cuja decisão de rebaixar ou manter difere da decisão na frase revisada,"
            " e ``novos/perdidos'' conta as mudanças que criam e que removem um rebaixamento. ECE e"
            " confiança média usam a temperatura ajustada nas frases revisadas de validação. Valores"
            " em \\%, exceto contagens.",
        )
        + "}\\label{tab:robustez}",
        # 3pt: com 4pt os rotulos em portugues estouram a largura do texto
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\hline\\hline",
        tr(
            "Input form & Macro F1 & F1 Pos. & Recall Neg. & Prec.\\ Neg. & Pred.\\ Neg. & Flips & New/lost & ECE conf. & Mean conf. \\\\",
            "Forma da entrada & F1 macro & F1 Pos. & Recall Neg. & Prec.\\ Neg. & Pred.\\ Neg. & Mudanças & Novos/perdidos & ECE conf. & Conf.\\ média \\\\",
        ),
        "\\hline",
    ]
    for v in ("limpo", "legenda", "legenda+pal10", "legenda+pal20", "legenda+let05", "legenda+let10"):
        d = r["variantes"].get(v)
        if not d:
            continue
        dp = lambda k: f" ({dec(100 * d[k + '_dp'], 1)})" if d["sementes"] > 1 else ""
        lin.append(
            f"{VAR(v)} & {pnum(d['f1_macro'])}{dp('f1_macro')} & {pnum(d['f1_pos'])} & {pnum(d['recall_neg'])}"
            f" & {pnum(d['precisao_neg'])} & {pnum(d['taxa_pred_neg'])} & {pnum(d['mudanca_rebaixamento'])}"
            f" & {dec(d['rebaixamentos_novos'], 0)}/{dec(d['rebaixamentos_perdidos'], 0)}"
            f" & {pnum(d['ece_topo'])} & {pnum(d['conf_media'])} \\\\"
        )
    lin += ["\\hline\\hline", "\\end{tabular}", "\\end{table*}"]
    grava_tabela("tab-robustez.tex", lin)


# ------------------------------------------------------------- classificador


def macros_classificador(m: Macros) -> None:
    """Desempenho do retreino no teste retido (sem temperatura: e o sistema como esta)."""
    import numpy as np

    import metricas as M
    from treino import carrega_corpus

    d = np.load(RESULTADOS / "logits_referencia.npz", allow_pickle=True)
    itens = carrega_corpus()
    y = np.array([itens[i]["rotulo"] for i in d["idx_teste"]])
    p = M.ensemble(d["logits_teste"])
    pc = M.por_classe(y, p.argmax(1))
    m("clsFUmMacro", pct(pc["f1_macro"]))
    m("clsAcuracia", pct(pc["acuracia"]))
    m("clsFUmNeg", pct(pc["neg"]["f1"]))
    m("clsRecallNeg", pct(pc["neg"]["recall"]))
    meta = json.loads(str(d["meta"]))
    m("clsMinutos", dec(meta["minutos"], 0))
    m("clsNTeste", inteiro(len(y)))
    m("clsNResto", inteiro(len(d["idx_resto"])))
    m("clsNTrabalho", inteiro(len(itens)))
    total = json.load(open(RESULTADOS / "corpus_resumo.json", encoding="utf-8"))["total"]
    m("clsNExcluidas", inteiro(total - len(itens)))
    rep = carrega("reproducao.json")
    if rep:
        m("repMesmaClasse", inteiro(rep["mesma_classe"]))
        expo = int(np.floor(np.log10(rep["max_dif_prob"]))) + 1
        m("repMaxDifExpoente", str(expo))  # a maior diferenca e menor que 10^expo


# --------------------------------------------------------------------- main


def macros_amostragem(m: Macros, a: dict) -> None:
    """Amostragem de tres trechos e rotulos Negativo entre os nao rebaixados (RQ2 e discussao)."""
    m("amostraMin", inteiro(a["min_frases"]))
    for e, b in a["esquemas"].items():
        E = letras(e)
        if e == "video":
            m("amostraVideoN", inteiro(b["n_videos"]))
        m(f"amostra{E}Muda", pct(b["muda_modelo"]))
        m(f"amostra{E}Rotulo", pct(b["muda_rotulo"]))
        m(f"amostra{E}AcimaDez", inteiro(b["videos_acima_10"]))
        for c in ("adulta", "educativa"):
            m(f"amostra{E}{letras(c)}", pct(b["por_categoria"][c]["muda_modelo"]))
        o = b["omissao"]
        m(f"omissao{E}Todas", pct(o["todas"]["taxa"]))
        m(f"omissao{E}IC", ic(o["todas"]["ic"]))
        for cor in ("amarela", "verde"):
            m(f"omissao{E}{letras(cor)}", pct(o[cor]["taxa"]))
        for c in ("adulta", "narrativa", "educativa"):
            m(f"omissao{E}{letras(c)}", pct(o["por_categoria"][c]["taxa"]))


# ---------------------------------------------------------------- sementes


def macros_sementes(m: Macros, s: dict) -> None:
    """Protocolo S: media e desvio-padrao amostral entre execucoes (dp sem o sinal de %)."""

    def md(nome, v, extremos=False):
        m(nome, pct(v["media"]))
        m(f"{nome}Dp", dec(100 * v["dp"], 1))
        if extremos:
            m(f"{nome}Min", dec(100 * v["min"], 1))
            m(f"{nome}Max", dec(100 * v["max"], 1))

    def pontos(nome, v, extremos=False):
        m(nome, dec(100 * v["media"], 1))
        m(f"{nome}Dp", dec(100 * v["dp"], 1))
        if extremos:
            m(f"{nome}Min", dec(100 * v["min"], 1))
            m(f"{nome}Max", dec(100 * v["max"], 1))

    METRICAS = {"f1_macro": "FUm", "recall_neg": "RecallNeg", "fronteira": "Fronteira"}
    esquemas = ("frase", "video", "serie")
    if s.get("custo"):
        m("semTreinos", inteiro(s["custo"]["n_treinos"]))
        m("semHoras", dec(s["custo"]["horas_estimadas"], 0))
        m("semMinMediana", dec(s["custo"]["mediana_min"], 1))
    m("semNTreino", inteiro(s["variacao"]["serie"]["treino"]["f1_macro"]["n"]))
    m("semNParticao", inteiro(s["variacao"]["serie"]["particao"]["f1_macro"]["n"]))
    for e in esquemas:
        for k, K in METRICAS.items():
            md(f"sem{letras(e)}{K}", s["variacao"][e]["treino"][k], extremos=True)
            md(f"semPart{letras(e)}{K}", s["variacao"][e]["particao"][k], extremos=True)
    # execucoes distintas: a de semente de treino 1 e particao 42 entra nas duas series
    m("semNExecucoes", inteiro(s["variacao"]["serie"]["treino"]["f1_macro"]["n"] + s["variacao"]["serie"]["particao"]["f1_macro"]["n"] - 1))
    dps = [s["variacao"][e]["treino"]["f1_macro"]["dp"] for e in esquemas]
    m("semFUmDpMaior", dec(100 * max(dps), 1))
    for e, b in s["diferencas"].items():
        pontos(f"semDif{letras(e)}FUm", b["treino"], extremos=True)
        pontos(f"semPartDif{letras(e)}FUm", b["particao"], extremos=True)
        pontos(f"semDif{letras(e)}RecallNeg", b["recall_neg"], extremos=True)
        todas = b["treino"]["valores"] + b["particao"]["valores"]
        m(f"semDif{letras(e)}FUmFaixaMin", dec(100 * min(todas), 1))
        m(f"semDif{letras(e)}FUmFaixaMax", dec(100 * max(todas), 1))

    if "pareado" in s:
        p = s["pareado"]
        m("parNTreino", inteiro(p["n_treino"]))
        m("parNSementes", inteiro(p["diferencas"]["serie"]["n"]))
        for e in esquemas:
            for k, K in METRICAS.items():
                md(f"par{letras(e)}{K}", p["esquemas"][e][k])
        for e, v in p["diferencas"].items():
            pontos(f"parDif{letras(e)}FUm", v, extremos=True)
        for e, v in p.get("diferencas_sem_controle", {}).items():
            pontos(f"parBaseDif{letras(e)}FUm", v, extremos=True)

    for e, bl in s["ruido"].items():
        for v, d in bl.items():
            N = f"semRuido{letras(e)}{letras(v)}"
            md(f"{N}FUm", d["f1_macro"])
            md(f"{N}RecallNeg", d["recall_neg"])
            md(f"{N}PrecNeg", d["precisao_neg"])
            md(f"{N}Muda", d["muda_rebaixa"])
            m(f"{N}Novos", pct(d["novos"]["media"]))
            m(f"{N}Perdidos", pct(d["perdidos"]["media"]))
            m(f"{N}Ece", pct(d["ece"]["media"]))
            m(f"{N}Conf", pct(d["conf"]["media"]))

    for e, b in s["publico"].items():
        for lado, L in (("base", "Base"), ("equilibrado", "Equi")):
            N = f"pub{letras(e)}{L}"
            md(f"{N}NarrRecall", b[lado]["narr_recall"])
            md(f"{N}NarrPrecisao", b[lado]["narr_precisao"])
            md(f"{N}FUm", b[lado]["f1_macro"])
            md(f"{N}RecallNeg", b[lado]["recall_neg"])
            m(f"{N}Indevidos", dec(b[lado]["inf_videos_indevidos"]["media"], 1))
            m(f"{N}Certos", dec(b[lado]["inf_videos_certos"]["media"], 1))

    for e, b in s["conclusoes"].items():
        N = f"conc{letras(e)}"
        for k, K in (("ece_antes", "EceAntes"), ("ece_depois", "EceDepois"), ("ece_tref", "EceTRef"), ("frac_alta", "FracAlta"),
                     ("cap_confianca", "CapConfianca"), ("cap_decisao", "CapDecisao"), ("cap_meio", "CapMeio")):
            md(f"{N}{K}", b[k])
        pontos(f"{N}GanhoDecisao", b["ganho_decisao"], extremos=True)
        pontos(f"{N}GanhoMeio", b["ganho_meio"], extremos=True)
        for k, K in (("videos_concordam", "Concorda"), ("inf_videos_indevidos", "InfIndevidos")):
            m(f"{N}{K}Min", inteiro(b[k]["min"]))
            m(f"{N}{K}Max", inteiro(b[k]["max"]))

    if "referencia" in s:
        for lado, L in (("ensemble", "Ens"), ("modelo_unico", "Unico")):
            for k, K in METRICAS.items():
                md(f"semRef{L}{K}", s["referencia"][lado][k], extremos=True)

    grava_tabela("tab-sementes.tex", tabela_sementes(s))


def tabela_sementes(s: dict) -> list[str]:
    g = carrega("generalizacao.json")["esquemas"]
    nt, np_ = s["variacao"]["serie"]["treino"]["f1_macro"]["n"], s["variacao"]["serie"]["particao"]["f1_macro"]["n"]
    ng = s["pareado"]["diferencas"]["serie"]["n"] if "pareado" in s else 0
    cel = lambda v: f"{pnum(v['media'])} $\\pm$ {dec(100 * v['dp'], 1)}"
    lin = [
        CABECALHO,
        "\\begin{table}[!t]",
        "\\caption{"
        + tr(
            f"Protocol S: variation of the results between training runs. ``Original'' is the run of"
            f" Table~\\ref{{tab:generalizacao}}. The other columns give the mean $\\pm$ the sample standard deviation over"
            f" {nt} training seeds, {np_} partition seeds and, with \\protSerieTreinoMin{{}} training sentences for"
            f" every model, {ng} training seeds. Values in \\%.",
            f"Protocolo S: variação dos resultados entre execuções de treino. ``Original'' é a execução da"
            f" Tabela~\\ref{{tab:generalizacao}}. As outras colunas trazem a média $\\pm$ o desvio-padrão amostral sobre"
            f" {nt} sementes de treino, {np_} sementes de partição e, com \\protSerieTreinoMin{{}} frases de treino em"
            f" todos os modelos, {ng} sementes de treino. Valores em \\%.",
        )
        + "}\\label{tab:sementes}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\hline\\hline",
        tr(
            "Partition & Original & Training seeds & Partition seeds & Equal size \\\\",
            "Partição & Original & Sem.\\ de treino & Sem.\\ de partição & Mesmo tamanho \\\\",
        ),
    ]
    for k, kg, nome in (
        ("f1_macro", "f1_macro", tr("Macro F1", "F1 macro")),
        ("recall_neg", "recall_neg", tr("Recall on Negative", "Recall em Negativo")),
        ("fronteira", "erro_fronteira", tr("Boundary errors", "Erros de fronteira")),
    ):
        lin += ["\\hline", f"\\multicolumn{{5}}{{@{{}}l}}{{\\rule{{0pt}}{{2.4ex}}\\emph{{{nome}}}}} \\\\"]
        for e in ("frase", "video", "serie"):
            v = s["variacao"][e]
            igual = cel(s["pareado"]["esquemas"][e][k]) if "pareado" in s else "--"
            lin.append(f"{ESQ(e)} & {pnum(g[e][kg])} & {cel(v['treino'][k])} & {cel(v['particao'][k])} & {igual} \\\\")
    return lin + ["\\hline\\hline", "\\end{tabular}", "\\end{table}"]


# ---------------------------------------------------------------- prototipo

CONJ = {"titulo": "Titulo", "titulo_frases": "TituloFrases", "titulo_frases_neg0": "SemNeg", "titulo_frases_64": "Curto",
        "frases3": "Frases", "publicado": "Publicado", "projetado": "Projetado", "projetado_asr": "ProjetadoAsr"}


def macros_prototipo(m: Macros, p: dict) -> None:
    """O que o prototipo le (secao 3.2 e RQ5): blocos de texto, configuracao e legenda real."""
    ent = p["entrada"]
    v0 = ent["video"]
    m("protoVideos", inteiro(v0["titulo"]["bloco"]["n"]["media"]))
    m("protoOraculo", inteiro(v0["titulo"]["bloco"]["n_oraculo"]["media"]))
    m("protoVideosAdulta", inteiro(v0["titulo"]["categorias"]["adulta"]))
    if "publicado" in v0:
        m("protoDescVideos", inteiro(v0["publicado"]["bloco"]["n"]["media"]))
        m("protoDescOraculo", inteiro(v0["publicado"]["bloco"]["n_oraculo"]["media"]))
        for c in ("adulta", "educativa", "narrativa"):
            m(f"protoDesc{letras(c)}", inteiro(v0["publicado"]["categorias"][c]))
    if "projetado_asr" in v0:
        m("protoAsrVideos", inteiro(v0["projetado_asr"]["bloco"]["n"]["media"]))
        m("protoAsrOraculo", inteiro(v0["projetado_asr"]["bloco"]["n_oraculo"]["media"]))
    for e, bl in ent.items():
        E = letras(e)
        m(f"proto{E}MediaConcorda", pct(bl["titulo"]["media_das_frases"]["concorda"]["media"]))
        m(f"proto{E}MediaInfIndevidos", dec(bl["titulo"]["media_das_frases"]["inf_indevidos"]["media"], 1))
        for n, N in CONJ.items():
            if n not in bl:
                continue
            b = bl[n]["bloco"]
            m(f"proto{E}{N}Concorda", pct(b["concorda"]["media"]))
            m(f"proto{E}{N}ConcordaMin", pct(b["concorda"]["min"]))
            m(f"proto{E}{N}ConcordaMax", pct(b["concorda"]["max"]))
            for k, K in (("perdidos", "Perdidos"), ("indevidos", "Indevidos"), ("inf_indevidos", "InfIndevidos")):
                m(f"proto{E}{N}{K}", dec(b[k]["media"], 1))
                m(f"proto{E}{N}{K}Min", inteiro(b[k]["min"]))
                m(f"proto{E}{N}{K}Max", inteiro(b[k]["max"]))
            if b.get("recall"):
                m(f"proto{E}{N}Recall", pct(b["recall"]["media"]))

    t = p["tokens"]
    m("protoTokTituloFrases", inteiro(t["titulo_frases"]["mediana"]))
    m("protoTokTituloFrasesAcima", pct(t["titulo_frases"]["acima_128"]))
    if "publicado" in t:
        m("protoTokPublicado", inteiro(t["publicado"]["mediana"]))
        m("protoTokProjetado", inteiro(t["projetado"]["mediana"]))
    if "truncamento" in p:
        m("protoTruncTodas", inteiro(p["truncamento"]["perde_todas"]))
        m("protoTruncOraculo", inteiro(p["truncamento"]["perde_todas_oraculo"]))
        m("protoTruncParte", inteiro(p["truncamento"]["perde_parte"]))

    for e, c in p["config"].items():
        E = letras(e)
        m(f"protoConfig{E}FUmRef", pct(c["f1_ref"]["media"]))
        m(f"protoConfig{E}FUmProto", pct(c["f1_proto"]["media"]))
        m(f"protoConfig{E}MudaClasse", pct(c["muda_classe"]["media"]))
        m(f"protoConfig{E}MudaRebaixa", pct(c["muda_rebaixa"]["media"]))
        m(f"protoConfig{E}RecallRef", pct(c["recall_ref"]["media"]))
        m(f"protoConfig{E}RecallProto", pct(c["recall_proto"]["media"]))

    grava_tabela("tab-prototipo.tex", tabela_prototipo(p))
    for i, (e, a) in enumerate(p["legenda"].items()):
        if i == 0:  # iguais nos dois esquemas: dependem so da coleta
            m("asrVideos", inteiro(a["n_videos"]))
            m("asrFrases", inteiro(a["n"]))
            m("asrWerMedio", pct(a["wer_medio"]))
            m("asrWerMediana", pct(a["wer_mediana"]))
            m("asrSemErro", pct(a["sem_erro"]))
            m("asrNeg", inteiro(a["rotulos"][0]))
        E = letras(e)
        for k, K in (("f1_corpus", "FUmCorpus"), ("f1_asr", "FUmAsr"), ("recall_corpus", "RecallCorpus"), ("recall_asr", "RecallAsr"),
                     ("muda_classe", "MudaClasse"), ("muda_rebaixa", "MudaRebaixa"), ("ece_corpus", "EceCorpus"), ("ece_asr", "EceAsr"),
                     ("conf_corpus", "ConfCorpus"), ("conf_asr", "ConfAsr"), ("ac_corpus", "AcCorpus"), ("ac_asr", "AcAsr")):
            if a.get(k):
                m(f"asr{E}{K}", pct(a[k]["media"]))
        for k, K in (("novos", "Novos"), ("perdidos", "Perdidos")):
            m(f"asr{E}{K}", dec(a[k]["media"], 1))
            m(f"asr{E}{K}Min", inteiro(a[k]["min"]))
            m(f"asr{E}{K}Max", inteiro(a[k]["max"]))


def tabela_prototipo(p: dict) -> list[str]:
    """Decisao de rebaixar o video a partir de cada texto, contra a regra aplicada aos rotulos."""
    e = "serie"
    bl = p["entrada"][e]
    nomes = {
        "media": tr("All annotated sentences (mean)", "Todas as frases anotadas (média)"),
        "titulo": tr("Title only (released)", "Só o título (publicado)"),
        "titulo_frases": tr("Title + 3 sentences (designed)", "Título + 3 frases (projetado)"),
        "titulo_frases_neg0": tr("\\quad without negation marking", "\\quad sem marcar negação"),
        "titulo_frases_64": tr("\\quad cut at 64 tokens", "\\quad cortado em 64 tokens"),
        "frases3": tr("3 sentences, no title", "3 frases, sem título"),
        "publicado": tr("Title + description (released)", "Título + descrição (publicado)"),
        "projetado": tr("Title + descr.\\ + 3 sentences (designed)", "Título + descr.\\ + 3 frases (projetado)"),
    }
    um = lambda x: dec(x, 1)
    lin = [
        CABECALHO,
        "\\begin{table}[!t]",
        "\\caption{"
        + tr(
            "What the prototype would demote, by the text that reaches the classifier, on unseen series (mean of five training seeds;"
            " negation marked and 128 tokens unless stated). The released prototype reads the title alone when a video has no"
            " description. The reference is the demotion rule applied to the human labels of all"
            " the annotated sentences of each video. ``Agree'': videos with the same decision as the reference. ``Missed'' and"
            " ``Undue'': videos that the reference demotes and the text does not, and the reverse; ``child'' counts the undue"
            " demotions of children's videos.",
            "O que o protótipo rebaixaria, conforme o texto que chega ao classificador, em séries não vistas (média de cinco sementes"
            " de treino; negação marcada e 128 tokens, salvo indicação). O protótipo publicado lê só o título quando o vídeo não tem"
            " descrição. A referência é a regra de rebaixamento aplicada aos rótulos"
            " humanos de todas as frases anotadas de cada vídeo. ``Concorda'': vídeos com a mesma decisão da referência. ``Perdidos'' e"
            " ``Indevidos'': vídeos que a referência rebaixa e o texto não, e o inverso; ``infantis'' conta os rebaixamentos"
            " indevidos de vídeos infantis.",
        )
        + "}\\label{tab:prototipo}",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\hline\\hline",
        tr("Text read by the classifier & $n$ & Agree & Missed & Undue & child \\\\",
           "Texto lido pelo classificador & $n$ & Concorda & Perdidos & Indevidos & infantis \\\\"),
    ]
    for grupo, chaves in ((("titulo",), ("media", "titulo", "titulo_frases", "titulo_frases_neg0", "titulo_frases_64", "frases3")),
                          (("publicado",), ("publicado", "projetado"))):
        if grupo[0] not in bl:
            continue
        b0 = bl[grupo[0]]
        lin += ["\\hline", f"\\multicolumn{{6}}{{@{{}}l}}{{\\rule{{0pt}}{{2.4ex}}\\emph{{"
                + tr(f"{inteiro(b0['bloco']['n']['media'])} videos, of which the reference demotes {inteiro(b0['bloco']['n_oraculo']['media'])}",
                     f"{inteiro(b0['bloco']['n']['media'])} vídeos, dos quais a referência rebaixa {inteiro(b0['bloco']['n_oraculo']['media'])}")
                + "}} \\\\"]
        for c in chaves:
            b = b0["media_das_frases"] if c == "media" else bl[c]["bloco"]
            lin.append(f"{nomes[c]} & {inteiro(b['n']['media'])} & {pnum(b['concorda']['media'])}\\% & {um(b['perdidos']['media'])}"
                       f" & {um(b['indevidos']['media'])} & {um(b['inf_indevidos']['media'])} \\\\")
    return lin + ["\\hline\\hline", "\\end{tabular}", "\\end{table}"]


def macros_versao_submetida(m: Macros, g: dict) -> None:
    """Generalizacao com os rotulos anteriores a revisao cega (versao submetida, tag
    jis-submetida-2026-10-30): mostra quanto da diferenca de RQ1 mudou com a revisao."""
    for k, v in g["diferencas"].items():
        m(f"ant{letras(k.replace('-', ' '))}FUm", dec(100 * v["delta_f1_macro"], 1))
    for e, b in g["esquemas"].items():
        E = letras(e)
        m(f"ant{E}FUmMacro", pct(b["f1_macro"]))
        nar = b["por_categoria"]["narrativa"]
        m(f"ant{E}NarrativaRecallNeg", pct(nar["recall_neg"]))
        m(f"ant{E}NarrativaPrecisaoNeg", pct(nar["precisao_neg"]))


def gera(idioma: str) -> None:
    global IDIOMA
    IDIOMA = idioma
    m = Macros()
    corpus = carrega("corpus_resumo.json")
    if corpus:
        macros_corpus(m, corpus)
    rean = carrega("reanotacao.json")
    if rean:
        macros_reanotacao(m, rean, carrega("revisao_corpus.json"))
    g = carrega("generalizacao.json")
    if g:
        macros_generalizacao(m, g)
    ga = carrega("versao-submetida/generalizacao.json")
    if ga:
        macros_versao_submetida(m, ga)
    c = carrega("calibracao.json")
    if c:
        macros_calibracao(m, c)
        macros_classificador(m)
    d = carrega("deferencia.json")
    if d:
        macros_deferencia(m, d)
    am = carrega("amostragem.json")
    if am:
        macros_amostragem(m, am)
    r = carrega("robustez.json")
    if r:
        macros_robustez(m, r)
    st = carrega("sementes.json")
    if st:
        macros_sementes(m, st)
    pr = carrega("prototipo.json")
    if pr:
        macros_prototipo(m, pr)
    lr = carrega("legendas_resumo.json")
    if lr:
        c = lr["contagens"]["todas"]
        m("asrPalavroes", inteiro(c["palavroes"]["n"]))
        m("asrPalavroesMantidos", inteiro(c["palavroes"]["mantidas"]))
        m("asrOutrasMantidas", pct(c["outras"]["taxa"]))
        m("asrFrasesComPalavrao", inteiro(c["frases_com_palavrao"]))
        m("asrFrasesPalavraoOmitido", inteiro(c["frases_palavrao_omitido"]))
        m("asrNegFrasesComPalavrao", inteiro(lr["contagens"]["negativas"]["frases_com_palavrao"]))
        m("asrMascaras", inteiro(lr["mascaras_na_legenda"]))

    cab = [CABECALHO, f"% Fonte: src/resultados/*.json ({time.strftime('%Y-%m-%d')}); idioma: {idioma}"]
    destino = (LATEX_PT if idioma == "pt" else LATEX) / "numeros.tex"
    destino.write_text("\n".join(cab + m.linhas) + "\n", encoding="utf-8")
    print(f"{len(m.linhas)} macros -> {destino}")


def main():
    prepara_saidas()
    for idioma in ("en", "pt"):
        gera(idioma)


if __name__ == "__main__":
    main()
