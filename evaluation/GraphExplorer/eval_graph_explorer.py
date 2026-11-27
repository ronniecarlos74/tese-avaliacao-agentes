"""
Avaliação do GraphExplorationAgent (métricas do Quadro 31: Hit@K, MRR, NDCG@K,
Context Relevance e Context Recall).

Três paradigmas sobre o mesmo gabarito, o mesmo universo de pares (nó, propriedade) e os
mesmos documentos do índice do próprio agente (nome, descrição de schema_descriptions.json e
amostras; warm_up_schema_index):
    1. Esparso puro   Jaccard entre os tokens do conceito e os do documento, sem acentos.
    2. Denso puro     Similaridade de cosseno com os mesmos documentos e o mesmo modelo de
                      embedding do agente (text-embedding-3-large), sem acesso ao banco.
                      É o estágio denso do agente isolado: a comparação vira uma ablação.
    3. Híbrido        O agente real (resolve_concept_ranked): fusão RRF das listas densa,
                      BM25 e da sondagem do banco, seguida da ordenação pelo LLM.

Gabarito: gold_standard_explorer.json. Cada item tem um par esperado e, quando o esquema
oferece duas casas legítimas para o conceito (ex.: 'acidente à noite' em PeriodoDia.periodo
ou FaseDia.fase), uma lista de alternativas aceitas.

Definições (rank = posição 1-indexada do primeiro par aceito na lista do paradigma):
    Hit@K              rank <= K, para K em {1, 3}.
    MRR                média de 1/rank (0 sem acerto).
    NDCG@3             1/log2(rank + 1) se rank <= 3; 0 caso contrário (um alvo por consulta).
    Context Recall@5   rank <= 5: o par certo está no contexto de 5 candidatos entregue adiante.
    Context Relevance  fração dos 3 primeiros candidatos cujo nó é um nó aceito: mede quanto
                       do contexto entregue é pertinente ao conceito (relevância no nível do nó).
    Validade           fração de consultas com lista não vazia e só com pares do esquema.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\GraphExplorer\\eval_graph_explorer.py
    venv\\Scripts\\python.exe data\\evaluation\\GraphExplorer\\eval_graph_explorer.py --limit 5
    venv\\Scripts\\python.exe data\\evaluation\\GraphExplorer\\eval_graph_explorer.py --only-baselines
"""
import argparse
import csv
import json
import logging
import math
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
GOLD_FILE = BASE / "gold_standard_explorer.json"
OUTPUT_DIR = BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"
EMBEDDING_MODEL = "text-embedding-3-large"  # o mesmo do índice do agente
CONTEXT_K = 5
CATEGORIES = ("DIRECT", "ABSTRACT", "COMPLEX")
PARADIGMS = ("esparso", "denso", "hibrido")


# ===================================================================
# Universo de candidatos (o mesmo do índice do agente)
# ===================================================================
def normalize(text):
    decomposed = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", normalize(text)))


def schema_entries(schema):
    """Pares (rótulo, propriedade) com o mesmo documento do índice do agente (warm_up_schema_index)."""
    descriptions_file = PROJECT_ROOT / "data" / "dicionario" / "schema_descriptions.json"
    descriptions = json.load(open(descriptions_file, encoding="utf-8")) if descriptions_file.exists() else {}
    readable = lambda name: re.sub(r"(?<!^)(?=[A-Z])", " ", name).replace("_", " ")
    entries = []
    for node in schema.get("nodes", []):
        label = node.get("label")
        for prop in node.get("properties", []):
            name = prop.get("name")
            if prop.get("projection_hint") == "exclude" or name in {"title"}:
                continue
            samples = " ".join(str(v).lower() for v in prop.get("sample_values", []) or [])[:300]
            document = f"{readable(label)} {readable(name)}: {descriptions.get(f'{label}.{name}', '')} Exemplos: {samples}"
            entries.append({"pair": (label, name), "signature": document, "tokens": tokens(document)})
    return entries


# ===================================================================
# Paradigmas
# ===================================================================
def rank_sparse(concept, entries):
    query = tokens(concept)
    scored = []
    for position, entry in enumerate(entries):
        union = query | entry["tokens"]
        score = len(query & entry["tokens"]) / len(union) if union else 0.0
        scored.append((-score, position, entry["pair"]))
    scored.sort()
    return [pair for _, _, pair in scored[:CONTEXT_K]]


class DenseRanker:
    def __init__(self, entries):
        from openai import OpenAI
        self.client = OpenAI()
        self.pairs = [e["pair"] for e in entries]
        vectors = self._embed([e["signature"] for e in entries])
        self.matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _embed(self, texts):
        response = self.client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
        return np.array([d.embedding for d in response.data], dtype=np.float32)

    def rank(self, concept):
        query = self._embed([normalize(concept).strip()])[0]
        scores = self.matrix @ (query / np.linalg.norm(query))
        order = np.argsort(-scores, kind="stable")[:CONTEXT_K]
        return [self.pairs[i] for i in order]


def rank_hybrid(agent, concept, schema):
    ranked = agent.resolve_concept_ranked(concept, schema)
    pairs = []
    for item in ranked:
        get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
        pairs.append((get("node"), get("property")))
    return pairs[:CONTEXT_K]


# ===================================================================
# Métricas
# ===================================================================
def accepted_pairs(item):
    return {(item["expected_node"], item["expected_property"])} | {tuple(a) for a in item.get("alternatives", [])}


def score(item, ranked, valid_pairs):
    accepted = accepted_pairs(item)
    accepted_nodes = {node for node, _ in accepted}
    rank = next((i for i, pair in enumerate(ranked, start=1) if tuple(pair) in accepted), None)
    top3 = ranked[:3]
    return {
        "rank": rank,
        "Hit@1": rank == 1,
        "Hit@3": rank is not None and rank <= 3,
        "MRR": 1.0 / rank if rank else 0.0,
        "NDCG@3": 1.0 / math.log2(rank + 1) if rank and rank <= 3 else 0.0,
        "Context_Recall@5": rank is not None and rank <= CONTEXT_K,
        "Context_Relevance": sum(node in accepted_nodes for node, _ in top3) / 3 if top3 else 0.0,
        "Valid": bool(ranked) and all(tuple(pair) in valid_pairs for pair in ranked),
    }


METRICS = ("Hit@1", "Hit@3", "MRR", "NDCG@3", "Context_Relevance", "Context_Recall@5", "Valid")


def summarize(rows):
    if not rows:
        return {"n": 0}
    out = {"n": len(rows)}
    for metric in METRICS:
        out[metric] = round(sum(float(r[metric]) for r in rows) / len(rows), 4)
    out["Latency_ms"] = round(sum(r["Latency_ms"] for r in rows) / len(rows), 1)
    out["Errors"] = sum(bool(r["Error"]) for r in rows)
    return out


# ===================================================================
# Execução
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description="Avalia o GraphExplorationAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros conceitos.")
    parser.add_argument("--only-baselines", action="store_true", help="Não roda o agente híbrido (sem chamadas ao LLM).")
    parser.add_argument("--rescore", help="Recalcula as métricas de um CSV salvo com o gabarito atual, sem rodar os paradigmas.")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")

    schema = json.load(open(SCHEMA_FILE, encoding="utf-8"))
    gold = json.load(open(GOLD_FILE, encoding="utf-8"))
    if args.limit:
        gold = gold[:args.limit]
    entries = schema_entries(schema)
    valid_pairs = {e["pair"] for e in entries}
    unknown = [item["id"] for item in gold if not accepted_pairs(item) & valid_pairs]
    if unknown:
        raise SystemExit(f"Gabarito com alvo fora do esquema: {unknown}")

    results = []
    if args.rescore:
        by_id = {item["id"]: item for item in gold}
        with open(args.rescore, encoding="utf-8-sig") as f:
            saved = [r for r in csv.DictReader(f) if int(r["id"]) in by_id]
        for r in saved:
            item = by_id[int(r["id"])]
            ranked = [tuple(p) for p in json.loads(r["Ranked"])]
            results.append({"id": item["id"], "category": item["category"], "concept": item["concept"], "paradigm": r["paradigm"],
                            **score(item, ranked, valid_pairs), "Latency_ms": float(r["Latency_ms"]),
                            "Expected": json.dumps(sorted(accepted_pairs(item)), ensure_ascii=False),
                            "Ranked": r["Ranked"], "Error": r["Error"]})
        paradigms = [p for p in PARADIGMS if any(r["paradigm"] == p for r in results)]
        gold = []  # nada a executar

    else:
        paradigms = ["esparso", "denso"] + ([] if args.only_baselines else ["hibrido"])
        dense = DenseRanker(entries)
        agent = None
        if "hibrido" in paradigms:
            from agents import AGENT_TOOLS
            agent = AGENT_TOOLS["explorer"]
            agent.warm_up_schema_index(schema)  # o índice é montado no boot do sistema; fora da latência

    for item in gold:
        for paradigm in paradigms:
            error = ""
            start = time.perf_counter()
            try:
                if paradigm == "esparso":
                    ranked = rank_sparse(item["concept"], entries)
                elif paradigm == "denso":
                    ranked = dense.rank(item["concept"])
                else:
                    ranked = rank_hybrid(agent, item["concept"], schema)
            except Exception as exc:  # falha conta como lista vazia
                logging.error("Falha em %s no conceito %s: %s", paradigm, item["id"], exc)
                ranked, error = [], str(exc)
            latency = (time.perf_counter() - start) * 1000
            row = {"id": item["id"], "category": item["category"], "concept": item["concept"], "paradigm": paradigm,
                   **score(item, ranked, valid_pairs), "Latency_ms": round(latency, 1),
                   "Expected": json.dumps(sorted(accepted_pairs(item)), ensure_ascii=False),
                   "Ranked": json.dumps(ranked, ensure_ascii=False), "Error": error}
            results.append(row)
        print(f"[{item['id']:>3}] {item['concept'][:45]:<45} " + " ".join(
            f"{r['paradigm']}={r['rank'] or '-'}" for r in results if r["id"] == item["id"]))

    metrics = {}
    for paradigm in paradigms:
        rows = [r for r in results if r["paradigm"] == paradigm]
        metrics[paradigm] = {"Geral": summarize(rows),
                             **{c: summarize([r for r in rows if r["category"] == c]) for c in CATEGORIES}}

    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"explorer_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"explorer_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    header = f"{'Métrica':<20}" + "".join(f"{p:>12}" for p in paradigms)
    print("\n" + header + "\n" + "-" * len(header))
    for metric in METRICS + ("Latency_ms", "Errors"):
        print(f"{metric:<20}" + "".join(f"{metrics[p]['Geral'][metric]:>12}" for p in paradigms))
    print("\nHit@1 por categoria:")
    for c in CATEGORIES:
        print(f"  {c:<10}" + "".join(f"{metrics[p][c].get('Hit@1', '-'):>12}" for p in paradigms) + f"   (n={metrics[paradigms[0]][c]['n']})")
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


if __name__ == "__main__":
    main()
