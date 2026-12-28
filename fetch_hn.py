#!/usr/bin/env python3
"""
fetch_hn.py — baixa exaustivamente o discurso de solopreneurship do Hacker News.

A API Algolia (hn.algolia.com/api/v1) limita 1000 hits por query. Para puxar
*tudo* de um termo, paginamos por janela de data: ordenamos por data desc
(search_by_date) e, a cada lote, pedimos o próximo com created_at_i < menor
timestamp já visto. Isso varre o histórico inteiro sem o teto de 1000.

Puxa stories E comments (o texto em 1ª pessoa — onde mora o sinal agente->acao —
está majoritariamente nos comments). Dedup por objectID. Saída em JSONL.
"""

import json
import sys
import time
from pathlib import Path

import requests

API = "http://hn.algolia.com/api/v1/search_by_date"
OUT = Path(__file__).parent / "data" / "hn_raw.jsonl"

# Termos da espinha. Multi-palavra no Algolia = AND (doc precisa conter todas).
# Mantemos amplo mas ancorado em "solo/one-person + negócio".
QUERIES = [
    "solopreneur",
    "solo founder",
    "solo entrepreneur",
    "one person business",
    "one man startup",
    "indie hacker",
    "bootstrapped solo",
    "solo saas",
    "building in public",
]

# Campos que guardamos por hit (o resto do payload Algolia é descartado).
KEEP = (
    "objectID", "created_at", "created_at_i", "author", "title", "url",
    "story_text", "comment_text", "points", "num_comments",
    "parent_id", "story_id",
)


def fetch_query(query, tags, session, sleep=0.4):
    """Varre todos os hits de (query, tags) paginando por janela de data."""
    hits = []
    before = None  # timestamp limite superior (exclusivo)
    while True:
        params = {
            "query": query,
            "tags": tags,
            "hitsPerPage": 1000,
        }
        if before is not None:
            params["numericFilters"] = f"created_at_i<{before}"
        for attempt in range(4):
            try:
                r = session.get(API, params=params, timeout=30)
                r.raise_for_status()
                payload = r.json()
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == 3:
                    print(f"  ! falhou {query!r}/{tags}: {e}", file=sys.stderr)
                    return hits
                time.sleep(1.5 * (attempt + 1))
        batch = payload.get("hits", [])
        if not batch:
            break
        hits.extend(batch)
        oldest = min(h["created_at_i"] for h in batch)
        # se o lote veio incompleto (<1000), já varremos tudo dessa query
        if len(batch) < 1000:
            break
        # próxima janela: estritamente antes do mais antigo deste lote
        before = oldest
        time.sleep(sleep)
    return hits


def main():
    OUT.parent.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "solopreneurship-research/0.1 (academic)"

    seen = {}  # objectID -> row (dedup; registra quais queries casaram)
    for query in QUERIES:
        for tags in ("story", "comment"):
            batch = fetch_query(query, tags, session)
            new = 0
            for h in batch:
                oid = h["objectID"]
                if oid in seen:
                    seen[oid]["matched_queries"].append(query)
                    continue
                row = {k: h.get(k) for k in KEEP}
                row["type"] = tags
                row["matched_queries"] = [query]
                seen[oid] = row
                new += 1
            print(f"{query!r:28} [{tags:7}] {len(batch):5} hits  (+{new} novos, total {len(seen)})", flush=True)

    rows = sorted(seen.values(), key=lambda r: r["created_at_i"])
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # resumo rápido por ano
    from collections import Counter
    by_year = Counter(r["created_at"][:4] for r in rows)
    print(f"\n== {len(rows)} registros únicos salvos em {OUT}")
    print("por ano:", dict(sorted(by_year.items())))


if __name__ == "__main__":
    main()
