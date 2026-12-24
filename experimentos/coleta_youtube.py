"""Coleta o que o prototipo le de cada video do corpus: titulo, descricao e legenda.

Para avaliar o pipeline como ele roda (analise_prototipo.py) e o classificador sobre
transcricao automatica real (alinha_legendas.py) e preciso, de cada video, o titulo e a
descricao da pagina e a legenda em portugues. O script le os identificadores de
dados-completos/corpus-com-links.csv, que nao e publicado, e grava um JSON por video em
dados-completos/youtube/, tambem fora do repositorio publico: descricao e legenda sao
material de terceiros. O que se publica sao as predicoes, por codigo de video.

Dois modos, que se completam e podem ser retomados:

  python coleta_youtube.py --api        descricoes, pela API oficial (YouTube Data API v3).
                                        Le a chave da variavel de ambiente YOUTUBE_API_KEY.
                                        195 videos = 4 unidades da cota diaria de 10.000.
  python coleta_youtube.py              legendas (e a descricao que faltar), um video por vez,
                                        com pausa.

Nao baixa video nem audio. No segundo modo, para na primeira recusa do YouTube (bloqueio ou
limite), sem tentar contorna-la: basta rodar de novo em outro dia. --pausa aumenta o
intervalo entre requisicoes.

Requer google-api-python-client (--api) ou youtube-transcript-api e yt-dlp.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time

from caminhos import BASE, CORPUS

COMPLETOS = BASE.parent / "dados-completos"
COM_LINKS = COMPLETOS / "corpus-com-links.csv"
DESTINO = COMPLETOS / "youtube"
ID_VALIDO = re.compile(r"[A-Za-z0-9_-]{11}")


def videos() -> dict[str, list[str]]:
    """{codigo do video: [identificadores com formato valido]}, na ordem do corpus."""
    le = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"), delimiter=";"))
    pub = le(CORPUS)
    # O arquivo com links ainda tem as linhas retiradas do corpus na revisao cega; as que
    # ficaram estao na mesma ordem.
    priv = []
    for r in le(COM_LINKS):
        if len(priv) < len(pub) and all(r[c] == pub[len(priv)][c] for c in ("TITULO", "FRASE")):
            priv.append(r)
    assert len(priv) == len(pub)
    out: dict[str, list[str]] = {}
    for a, b in zip(priv, pub):
        ids = out.setdefault(b["VIDEO"], [])
        i = (a["ID"] or "").strip()
        if ID_VALIDO.fullmatch(i) and "youtu" in (a["LINK"] or "") and i not in ids:
            ids.append(i)
    return {v: ids for v, ids in out.items() if ids}


def registro(v: str, ids: list[str]) -> dict:
    arq = DESTINO / f"{v}.json"
    if arq.exists():
        return json.load(open(arq, encoding="utf-8"))
    return {"video": v, "ids": ids, "erro": None}


def grava(reg: dict) -> None:
    reg["coletado_em"] = time.strftime("%Y-%m-%d")
    with open(DESTINO / f"{reg['video']}.json", "w", encoding="utf-8") as fh:
        json.dump(reg, fh, ensure_ascii=False)


def pela_api(alvo: dict[str, list[str]]) -> None:
    from googleapiclient.discovery import build

    chave = os.environ.get("YOUTUBE_API_KEY")
    if not chave:
        raise SystemExit("Defina a variavel de ambiente YOUTUBE_API_KEY (a mesma chave do prototipo).")
    yt = build("youtube", "v3", developerKey=chave, cache_discovery=False)
    todos = [i for ids in alvo.values() for i in ids]
    achados = {}
    for k in range(0, len(todos), 50):
        r = yt.videos().list(part="snippet", id=",".join(todos[k : k + 50])).execute()
        achados.update({x["id"]: x["snippet"] for x in r.get("items", [])})
    for v, ids in alvo.items():
        reg = registro(v, ids)
        i = next((x for x in ids if x in achados), None)
        if i:
            reg.update(id=i, titulo=achados[i]["title"], descricao=achados[i].get("description") or "",
                       canal=achados[i].get("channelTitle"), erro=None)
        elif "descricao" not in reg:
            reg["erro"] = "indisponivel na API"
        grava(reg)
    print(f"{len(achados)} de {len(todos)} identificadores ainda disponiveis")


def legenda(api, i: str, pausa: float) -> dict:
    """Legendas em portugues: a manual e a automatica, se houver."""
    res = {}
    for t in api.list(i):
        if not t.language_code.startswith("pt"):
            continue
        chave = "automatica" if t.is_generated else "manual"
        if chave not in res:
            res[chave] = [{"t": round(s.start, 2), "d": round(s.duration, 2), "x": s.text} for s in t.fetch()]
            time.sleep(pausa / 2)
    return res


def pela_pagina(alvo: dict[str, list[str]], pausa: float, maximo: int) -> None:
    import yt_dlp
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api import _errors as E

    recusas = tuple(getattr(E, n) for n in ("RequestBlocked", "IpBlocked") if hasattr(E, n))
    api = YouTubeTranscriptApi()
    ydl = yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True, "noprogress": True,
                            "ignore_no_formats_error": True})
    feitos = 0
    for v, ids in alvo.items():
        reg = registro(v, ids)
        if "legendas" in reg or reg.get("erro"):
            continue
        for i in ([reg["id"]] if "descricao" in reg else ids):
            reg["id"] = i
            if "descricao" not in reg:
                try:
                    info = ydl.extract_info(i, download=False, process=False)
                    reg.update(titulo=info.get("title"), descricao=info.get("description") or "",
                               canal=info.get("channel"), erro=None)
                except yt_dlp.utils.DownloadError as e:
                    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
                    if "confirm you" in msg or "429" in msg:
                        raise SystemExit(f"YouTube recusou a coleta em {v}: parando.")
                    reg["erro"] = msg[:200]
                    time.sleep(pausa)
                    continue
                time.sleep(pausa)
            try:
                reg["legendas"] = legenda(api, i, pausa)
            except recusas as e:
                raise SystemExit(f"YouTube recusou as legendas em {v}: parando ({type(e).__name__}). Tente outro dia.")
            except E.CouldNotRetrieveTranscript as e:
                reg["legendas"], reg["sem_legenda"] = {}, type(e).__name__
            break
        grava(reg)
        feitos += 1
        print(v, "ERRO" if reg["erro"] else {k: len(x) for k, x in reg["legendas"].items()}, flush=True)
        time.sleep(pausa)
        if maximo and feitos >= maximo:
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", action="store_true", help="descricoes pela API oficial")
    ap.add_argument("--pausa", type=float, default=6.0, help="segundos entre requisicoes")
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()
    DESTINO.mkdir(parents=True, exist_ok=True)
    alvo = videos()
    print(f"{len(alvo)} videos com identificador de formato valido", flush=True)
    pela_api(alvo) if args.api else pela_pagina(alvo, args.pausa, args.max)


if __name__ == "__main__":
    main()
