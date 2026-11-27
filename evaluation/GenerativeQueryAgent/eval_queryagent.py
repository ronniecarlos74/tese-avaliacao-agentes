"""
Avaliação isolada do GenerativeQueryAgent (métricas do Quadro 31: CVR, SAR, DA e PSJS).

Teste de bancada: cada item traz a pergunta, o plano de raciocínio e os parâmetros do gabarito, que
vão direto ao agente real com o resumo do esquema completo e três exemplos recuperados no FAISS
(DynamicExampleProvider), como no fluxo. Isola o gerador de erros das etapas anteriores. Pergunta de proporção
recebe também o contrato de proporção (ratio_plan_fields), que no fluxo o plano estrutural acrescenta.

Definições:
    CVR   A consulta gerada executa no Neo4j sem erro.
    SAR   Todos os rótulos, tipos de relacionamento e propriedades (alias.propriedade) citados na consulta
          existem no esquema.
    DA    Critério do Spider 2.0 (Lei et al., 2025), o mesmo da avaliação do QueryPlanRanker: o resultado
          tem o mesmo número de linhas do gabarito e cada coluna do gabarito aparece entre as colunas do
          resultado, comparadas como listas ordenadas de valores (textos sem caixa e acentos, números
          arredondados a 2 casas), sem depender do nome ou da ordem. Colunas a mais não reprovam.
    PSJS  Jaccard entre os multiconjuntos de linhas normalizadas (textos sem caixa e acentos, números a 4
          casas, a linha vira a tupla ordenada dos seus valores): |Rgen ∩ Rgold| / |Rgen ∪ Rgold|.
          Consulta que falha vale 0 em DA e PSJS.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\GenerativeQueryAgent\\eval_queryagent.py
    venv\\Scripts\\python.exe data\\evaluation\\GenerativeQueryAgent\\eval_queryagent.py --limit 3
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
GOLD_FILE = BASE / "gold_standard.json"
OUTPUT_DIR = BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"
EXAMPLES_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_examples.json"


def norm_value(value):
    if isinstance(value, bool) or value is None:
        return str(value).lower()
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    if isinstance(value, (list, tuple)):
        return tuple(sorted(str(norm_value(v)) for v in value))
    text = unicodedata.normalize("NFKD", str(value).strip().lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def norm_rows(rows):
    out = Counter()
    for row in rows or []:
        values = row.values() if isinstance(row, dict) else [row]
        out[tuple(sorted((str(type(v).__name__), str(v)) for v in map(norm_value, values)))] += 1
    return out


def psjs(gen, gold):
    a, b = norm_rows(gen), norm_rows(gold)
    union = sum((a | b).values())
    return 1.0 if union == 0 else sum((a & b).values()) / union


def schema_alignment(cypher, schema):
    """Rótulos, relacionamentos e propriedades citados que não existem no esquema."""
    labels = {n["label"] for n in schema["nodes"]}
    rels = {r["type"] for r in schema["relationships"]}
    props = {n["label"]: {p["name"] for p in n["properties"]} for n in schema["nodes"]}
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "", cypher)
    problems = [f"rótulo {l}" for l in set(re.findall(r"\(\s*\w*\s*:\s*`?(\w+)`?", text)) if l not in labels]
    problems += [f"relacionamento {r}" for r in set(re.findall(r"\[\s*\w*\s*:\s*`?(\w+)`?", text)) if r not in rels]
    alias = dict(re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", text))
    for a, p in set(re.findall(r"\b(\w+)\.(\w+)\b", text)):
        if alias.get(a) in props and p not in props[alias[a]]:
            problems.append(f"propriedade {alias[a]}.{p}")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Avalia o GenerativeQueryAgent isolado.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens (números ou ids de regressão, como REG-Q22).")
    parser.add_argument("--rescore", help="Reexecuta no banco as consultas geradas de um CSV salvo e compara com o gabarito "
                                          "atual, sem chamar o gerador.")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    from agents import AGENT_TOOLS
    from workflow import ratio_plan_fields  # o mesmo contrato de proporção que o plano estrutural leva no fluxo
    from assets import DynamicExampleProvider
    from config import embeddings_model, neo4j_driver
    from utils import execute_cypher_query, summarize_schema_for_prompt
    sys.path.insert(0, str(BASE.parent / "QueryPlanRanker"))
    from eval_QueryPlanRanker import norm_columns, same_answer

    schema = json.load(open(SCHEMA_FILE, encoding="utf-8"))
    schema_snippets = summarize_schema_for_prompt(schema)
    gold = json.load(open(GOLD_FILE, encoding="utf-8"))
    if args.ids:
        gold = [item for item in gold if str(item["id"]) in set(args.ids)]
    if args.limit:
        gold = gold[:args.limit]
    generator = AGENT_TOOLS["query_generator"]
    examples = DynamicExampleProvider(str(EXAMPLES_FILE), embeddings_model)

    saved = {}
    if args.rescore:
        with open(args.rescore, encoding="utf-8-sig") as f:
            saved = {int(r["id"]): r for r in csv.DictReader(f)}
        gold = [item for item in gold if item["id"] in saved]

    rows = []
    for item in gold:
        query, error, gen_rows = "", "", []
        try:
            if args.rescore:
                query = saved[item["id"]]["consulta"]
                if saved[item["id"]]["erro"].startswith("gerador"):
                    error = saved[item["id"]]["erro"]
            else:
                plan = {**item["reasoning_plan"], **ratio_plan_fields(item["question"])}
                output = generator.execute_task(reasoning_plan=plan, params=item["params"],
                                                schema_snippets=schema_snippets,
                                                examples=examples.get_relevant_examples(item["question"], k=3),
                                                schema_json=schema, question=item["question"])
                query = output.get("query", "")
        except Exception as exc:
            error = f"gerador: {exc}"
        valid = False
        if query and not error:
            result = execute_cypher_query(neo4j_driver, query, item["params"])
            if result.get("error"):
                error = f"execução: {result['error']}"
            else:
                valid, gen_rows = True, result.get("response", [])
        gold_rows = execute_cypher_query(neo4j_driver, item["gold_cypher"], item["params"]).get("response", [])
        score = psjs(gen_rows, gold_rows) if valid else 0.0
        denotation = valid and same_answer(norm_columns(gen_rows), norm_columns(gold_rows))
        misaligned = schema_alignment(query, schema) if query else ["sem consulta"]
        rows.append({
            "id": item["id"], "pergunta": item["question"], "objetivo": item["reasoning_plan"].get("goal"),
            "CVR": valid, "SAR": not misaligned, "DA": denotation, "PSJS": round(score, 4),
            "linhas_geradas": len(gen_rows), "linhas_gabarito": len(gold_rows),
            "fora_do_esquema": json.dumps(misaligned, ensure_ascii=False), "consulta": query, "erro": error,
        })
        print(f"[{item['id']:>3}] CVR={'S' if valid else 'N'} SAR={'S' if not misaligned else 'N'} PSJS={score:.2f}")

    n = len(rows)
    metrics = {
        "n": n,
        "CVR": round(sum(r["CVR"] for r in rows) / n, 4),
        "SAR": round(sum(r["SAR"] for r in rows) / n, 4),
        "DA": round(sum(r["DA"] for r in rows) / n, 4),
        "PSJS": round(sum(r["PSJS"] for r in rows) / n, 4),
        "Erros_de_execucao": sum(r["erro"].startswith("execução") for r in rows),
        "Falhas_do_gerador": sum(r["erro"].startswith("gerador") for r in rows),
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"generative_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"generative_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


if __name__ == "__main__":
    main()
