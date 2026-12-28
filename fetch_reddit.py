#!/usr/bin/env python3
"""
fetch_reddit.py — baixa exaustivamente posts E comments de subreddits de solopreneurship.

A API oficial do Reddit nao pagina historico (so ~1000 posts recentes). Usamos o
Arctic Shift (espelho dos dumps pushshift): https://arctic-shift.photon-reddit.com/api.
Limite ~100 itens/request -> paginamos por JANELA DE DATA (created_utc), igual ao
fetch_hn.py: ordenamos asc, e a cada lote avancamos `after` pro ultimo created_utc visto,
deduplicando por id (a fronteira de 1s eh re-buscada e descartada na dedup).

A POPULACAO eh o proprio subreddit (r/indiehackers, r/solopreneur ja sao o filtro
tematico) — sem keyword, ao contrario do HN.

Papeis:
  r/indiehackers  -> cavalo de tracao do desenho PRE/POS (tem baseline pre-2022).
  r/solopreneur   -> populacao POS-choque pura + fato contextual (comunidade nasce no choque).

Saida:
  data/reddit_raw/<sub>_posts.jsonl, <sub>_comments.jsonl   — bruto por endpoint
  data/reddit_clean.jsonl                                   — unificado, schema = hn_clean
"""

import json
import sys
import time
from pathlib import Path

import requests

API = "https://arctic-shift.photon-reddit.com/api"
RAW_DIR = Path(__file__).parent / "data" / "reddit_raw"
CLEAN = Path(__file__).parent / "data" / "reddit_clean.jsonl"

SUBREDDITS = ["indiehackers", "solopreneur"]
LIMIT = 100  # teto do Arctic Shift por request
# Teto de data: choque eh 2022-11; capamos em 2025-01 -> pre completo + 2 anos pos.
# O boom de 2025-26 do indiehackers eh crescimento da comunidade, nao do choque (confound).
UNTIL = 1735689600  # 2025-01-01 UTC

POST_FIELDS = ("id", "created_utc", "author", "title", "selftext", "subreddit",
               "score", "num_comments", "link_flair_text", "url")
COMMENT_FIELDS = ("id", "created_utc", "author", "body", "subreddit",
                  "score", "link_id", "parent_id")

DEAD = {"[removed]", "[deleted]", "", None}


def fetch_all(endpoint, sub, fields, session, raw_fh, sleep=0.1):
    """Varre o historico de (endpoint, sub) paginando por created_utc asc, ate UNTIL.
    Grava cada item novo IMEDIATAMENTE em raw_fh (a prova de queda). Retorna a lista."""
    url = f"{API}/{endpoint}/search"
    seen_ids = set()
    items = []
    after = 1_000_000_000  # piso valido (2001; API rejeita after<~1e9). Reddit comeca em 2005.
    page = 0
    while True:
        params = {
            "subreddit": sub,
            "sort": "asc",
            "limit": LIMIT,
            "after": after,
            "fields": ",".join(fields),
        }
        for attempt in range(5):
            try:
                r = session.get(url, params=params, timeout=40, allow_redirects=False)
                if r.status_code in (301, 302, 307, 308):      # servico fora do ar costuma devolver redirecionamento em laco
                    raise requests.RequestException(f"redirecionamento ({r.status_code})")
                if r.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                payload = r.json()
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == 4:
                    print(f"  ! falhou {endpoint}/{sub} after={after}: {e}", file=sys.stderr)
                    return items
                time.sleep(1.5 * (attempt + 1))
        batch = payload.get("data") or []
        if not batch:
            break
        new = 0
        last = after
        for item in batch:
            cu = item.get("created_utc")
            if cu is not None:
                last = max(last, cu)
            iid = item.get("id")
            if iid and iid not in seen_ids:
                seen_ids.add(iid)
                items.append(item)
                raw_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                new += 1
        page += 1
        if page % 20 == 0:
            ts = time.strftime("%Y-%m", time.gmtime(last))
            print(f"    {endpoint}/{sub}: {len(items)} itens (em {ts})", flush=True)
        if last >= UNTIL:
            print(f"    {endpoint}/{sub}: atingiu teto {time.strftime('%Y-%m', time.gmtime(UNTIL))} "
                  f"({len(items)} itens)", flush=True)
            break
        if new == 0:
            break  # sem progresso -> fim
        after = last
        time.sleep(sleep)
    raw_fh.flush()
    return items


def to_clean_row(item, sub, kind):
    """Normaliza pro schema do hn_clean (story_text/comment_text/type/created_at)."""
    cu = item.get("created_utc")
    iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(cu)) if cu else None
    is_post = kind == "posts"
    return {
        "objectID": f"reddit_{item.get('id')}",
        "created_at": iso,
        "created_at_i": cu,
        "author": item.get("author"),
        "title": item.get("title") if is_post else None,
        "story_text": item.get("selftext") if is_post else None,
        "comment_text": None if is_post else item.get("body"),
        "type": "story" if is_post else "comment",
        "subreddit": sub,
        "source": "reddit",
        "score": item.get("score"),
        "num_comments": item.get("num_comments") if is_post else None,
    }


def has_text(row):
    if row["type"] == "story":
        # post: precisa de titulo OU selftext util
        body = row["story_text"]
        if body in DEAD:
            body = None
        return bool((row["title"] or "").strip()) or bool((body or "").strip())
    body = row["comment_text"]
    return body not in DEAD and bool((body or "").strip())


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "solopreneurship-research/0.1 (academic research)"

    clean_rows = []
    summary = {}
    for sub in SUBREDDITS:
        for kind, fields in (("posts", POST_FIELDS), ("comments", COMMENT_FIELDS)):
            print(f"\n== puxando r/{sub} [{kind}] ...", flush=True)
            raw_path = RAW_DIR / f"{sub}_{kind}.jsonl"
            with raw_path.open("w") as f:
                items = fetch_all(kind, sub, fields, session, f)
            print(f"   {len(items)} itens -> {raw_path}", flush=True)
            # acumula limpo
            kept = 0
            for it in items:
                row = to_clean_row(it, sub, kind)
                if has_text(row):
                    clean_rows.append(row)
                    kept += 1
            summary[f"{sub}/{kind}"] = (len(items), kept)

    if not clean_rows or any(raw == 0 for raw, _ in summary.values()):
        # o arquivo publico falhou ou esta fora do ar: nao grava um corpus vazio ou pela metade
        sys.exit("\nNADA GRAVADO: o arquivo publico nao devolveu " +
                 ", ".join(k for k, (raw, _) in summary.items() if raw == 0) +
                 ". Tente de novo mais tarde; data/reddit_clean.jsonl nao foi alterado.")
    clean_rows.sort(key=lambda r: r["created_at_i"] or 0)
    with CLEAN.open("w") as f:
        for row in clean_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # resumo: por sub/endpoint e por ano, com split do choque
    from collections import Counter
    print("\n================  RESUMO  ================")
    for k, (raw, kept) in summary.items():
        print(f"  {k:28} bruto={raw:6}  limpo={kept:6}")
    by_year = Counter((r["created_at"] or "?")[:4] for r in clean_rows)
    pre = sum(1 for r in clean_rows if (r["created_at"] or "") < "2022-11-30")
    pos = len(clean_rows) - pre
    print(f"\n  {len(clean_rows)} registros limpos -> {CLEAN}")
    print(f"  PRE-choque={pre}  POS-choque={pos}")
    print("  por ano:", dict(sorted(by_year.items())))
    # quanto do corpus usado no artigo voltou: o indice traz o id de cada item da coleta original, sem o texto
    index = Path(__file__).parent / "data" / "reddit_index.jsonl"
    if index.exists():
        original = {json.loads(l)["objectID"] for l in index.open()}
        got = {r["objectID"] for r in clean_rows}
        print(f"\n  coleta original: {len(original)} itens; recuperados agora: {len(original & got)} "
              f"({len(original & got) / len(original) * 100:.1f}%); novos, fora da coleta original: {len(got - original)}")


if __name__ == "__main__":
    main()
