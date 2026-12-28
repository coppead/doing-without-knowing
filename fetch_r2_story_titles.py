#!/usr/bin/env python3
"""
fetch_r2_story_titles.py — segunda rodada SSHO, PR-7: titulo do topico de cada comentario que e
post de construcao do HN pos-choque (para separar comentarios em topicos de IA dos demais).
Primeiro procura em data/hn_raw.jsonl; o que faltar vem da API publica do Algolia
(https://hn.algolia.com/api/v1/items/<id>). Ids sem titulo (item que nao e story, item removido)
ficam de fora e entram em analyze_r2_acts.py como "comment_unknown_thread".

Uso:   python3 -u fetch_r2_story_titles.py        (depois de analyze_r2_parse.py hn)
Saida: data/r2_story_titles_hn.json
"""
import json
import time
import urllib.request
from pathlib import Path

from analyze_network import SHOCK

DATA = Path(__file__).parent / "data"


def main():
    docs = {}
    for l in (DATA / "r2_docs_hn.jsonl").open():
        r = json.loads(l)
        docs[r["id"]] = r
    self_docs = set()
    for l in (DATA / "r2_acts_hn.jsonl").open():
        a = json.loads(l)
        if a["fam"] == "r" and a["comp"] and a["agent"] == "<SELF>":
            self_docs.add(a["doc"])
    need = {d["story_id"] for d in docs.values()
            if d["date"] >= SHOCK and d["id"] in self_docs and d["type"] == "comment"}
    titles = {}
    raw = DATA / "hn_raw.jsonl"
    if raw.exists():
        for l in raw.open():
            r = json.loads(l)
            if r.get("type") == "story" and r["objectID"] in need and r.get("title") and r["title"] != "None":
                titles[r["objectID"]] = r["title"]
    missing = sorted(need - set(titles))
    print(f"topicos: {len(need)}; no arquivo bruto: {len(titles)}; a buscar: {len(missing)}", flush=True)
    fail = 0
    for k, i in enumerate(missing, 1):
        try:
            req = urllib.request.Request(f"https://hn.algolia.com/api/v1/items/{i}",
                                         headers={"User-Agent": "research-script/1.0"})
            r = json.loads(urllib.request.urlopen(req, timeout=20).read())
            if r.get("title"):
                titles[i] = r["title"]
            else:
                fail += 1
        except Exception:
            fail += 1
        if k % 60 == 0:
            print(f"  {k}/{len(missing)} sem titulo={fail}", flush=True)
        time.sleep(0.12)
    (DATA / "r2_story_titles_hn.json").write_text(json.dumps(titles))
    print(f"titulos: {len(titles)}; sem titulo: {fail}")


if __name__ == "__main__":
    main()
