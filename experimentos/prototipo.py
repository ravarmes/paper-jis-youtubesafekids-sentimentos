"""O que o prototipo publicado faz com o texto de um video, reproduzido funcao a funcao.

Copia fiel do codigo em https://github.com/ravarmes/wics-2026 (conferido em 2026-12-14):
  app/core/youtube.py                        get_video_sentences -> frases_da_legenda
  app/filters/sentiment.py                   process             -> bloco
  app/nlp/models/bertimbau_sentiment.py      _clean_text, _handle_negations -> prepara

Diferenca encontrada nessa conferencia: search_videos guarda as tres frases da transcricao em
video_data["sentences"], e o filtro de sentimento le video_data["transcript"], que
search_videos nunca preenche. O classificador recebe so titulo e descricao. As duas versoes
sao avaliadas em analise_prototipo.py: a publicada (sem as frases) e a projetada (com elas).

Sem torch: pode ser importado por qualquer analise.
"""

from __future__ import annotations

import re

NEGACOES = ["não", "nao", "nunca", "jamais", "nem", "nenhum", "nenhuma", "sem"]
MAX_LEN = 128


def limpa(texto: str) -> str:
    return re.sub(r"\s+", " ", texto.replace('"""', "").replace('"', "")).strip()


def marca_negacao(texto: str) -> str:
    """Prefixa com NEG_ a palavra seguinte a uma negacao, na mesma ordem do original."""
    for neg in NEGACOES:
        trocas = [
            (m.group(0), f"{m.group(0).split()[0]} NEG_{m.group(1)}")
            for m in re.finditer(r"\b" + neg + r"\s+(\w+)", texto, re.IGNORECASE)
        ]
        for original, novo in reversed(trocas):
            texto = texto.replace(original, novo, 1)
    return texto


def prepara(texto: str, negacao: bool = True) -> str:
    texto = limpa(texto)
    return marca_negacao(texto) if negacao else texto


def bloco(titulo: str, descricao: str = "", transcricao: str = "") -> str:
    return f"{titulo} {descricao} {transcricao}"


def frases_da_legenda(segmentos: list[str]) -> dict[str, str]:
    """Primeira frase do primeiro decimo, do quinto do meio e do ultimo decimo dos segmentos."""
    n = len(segmentos)
    partes = {
        "inicio": segmentos[: max(1, n // 10)],
        "meio": segmentos[int(n * 0.4) : int(n * 0.6)],
        "fim": segmentos[max(0, n - n // 10) :],
    }

    def primeira(texto: str) -> str:
        texto = re.sub(r"\s+", " ", texto.strip())
        fim = re.search(r"[.!?]", texto)
        if fim:
            return texto[: fim.end()].strip()
        return texto[:100].strip() + ("..." if len(texto) > 100 else "")

    return {k: primeira(" ".join(v)) for k, v in partes.items()}
