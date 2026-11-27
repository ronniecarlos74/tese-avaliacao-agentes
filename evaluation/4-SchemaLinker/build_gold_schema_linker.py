"""
Monta o gabarito do SchemaLinkingAgent a partir das 100 perguntas da avaliação de ponta a ponta.

Cada pergunta do gabarito do pipeline traz a consulta Cypher que a responde, já executada contra o banco. Os rótulos
e as relações que o planejador precisa ver para escrever essa consulta saem dela: os rótulos dos nós do MATCH e as
triplas (origem, tipo, destino) dos padrões de relação. Cada rótulo e cada tripla são conferidos contra o esquema
atual do Neo4j (generate_full_schema, o mesmo que o servidor usa); item com elemento inexistente aborta a montagem.

A Q10 é continuação da Q09 ('Quantos deles envolveram caminhão?'): no fluxo, o vinculador recebe a pergunta já
reescrita pelo CoreferenceResolutionAgent, e o gabarito usa essa forma.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\4-SchemaLinker\\build_gold_schema_linker.py
"""
import contextlib
import io
import json
import logging
import os
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
PIPELINE_GOLD = ROOT / "data" / "evaluation" / "Pipeline" / "gold_standard_complete.json"
OUT = BASE / "input" / "gold_standard_schema_linker.json"
RESOLVED = {"Q10": "Quantos tombamentos aconteceram em Biguaçu em 2021 envolvendo caminhão?"}
NODE = r"\(\s*(\w*)\s*(?::\s*`?(\w+)`?)?[^()]*\)"
REL = re.compile(rf"(?={NODE}\s*(<?-)\s*\[\s*\w*\s*:\s*`?(\w+)`?[^\]]*\]\s*(->?)\s*{NODE})")


def cypher_elements(cypher):
    aliases = {a: l for a, l in re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", cypher)}
    labels = set(re.findall(r"\(\s*\w*\s*:\s*`?(\w+)`?", cypher))
    triples = set()
    for a1, l1, left, rel, right, a2, l2 in REL.findall(cypher):
        s, e = l1 or aliases.get(a1), l2 or aliases.get(a2)
        if not s or not e:
            continue
        triples.add((e, rel, s) if left == "<-" else (s, rel, e))
    return labels, triples


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        from config import neo4j_driver, NEO4J_DATABASE
        from utils import generate_full_schema
    schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    live_labels = {n["label"] for n in schema["nodes"]}
    live_triples = {(r["start"], r["type"], r["end"]) for r in schema["relationships"]}

    items, problems = [], []
    for x in json.load(open(PIPELINE_GOLD, encoding="utf-8")):
        labels, triples = cypher_elements(x["cypher"])
        bad = sorted(labels - live_labels) + [t for t in sorted(triples) if t not in live_triples]
        if bad:
            problems.append((x["id"], bad))
        items.append({"id": x["id"], "question": RESOLVED.get(x["id"], x["question"]), "dificuldade": x["dificuldade"],
                      "expected_labels": sorted(labels), "expected_triples": [list(t) for t in sorted(triples)],
                      "gold_cypher": x["cypher"]})
    if problems:
        raise SystemExit(f"Elementos fora do esquema atual: {problems}")
    OUT.parent.mkdir(exist_ok=True)
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} itens, {sum(len(i['expected_labels']) for i in items)} rótulos, "
          f"{sum(len(i['expected_triples']) for i in items)} triplas -> {OUT}")


if __name__ == "__main__":
    main()
