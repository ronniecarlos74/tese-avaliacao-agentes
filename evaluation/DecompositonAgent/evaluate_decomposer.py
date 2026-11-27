"""
Avaliação do QueryDecompositionAgent (métricas do Quadro 31: Topology Exact Match, Parameter
Binding Precision, Reasoning Quality por LLM-as-a-Judge e Fast-Path Efficiency).

Teste unitário: cada pergunta do gabarito vai direto ao agente real (execute_task), com os
parâmetros do gabarito e o resumo do esquema completo. Em produção o agente recebe o esquema já
filtrado pelo SchemaLinker e só é chamado quando o classificador de complexidade autoriza.

Definições:
    EM-T   A decisão de decompor coincide com o gabarito e, quando há decomposição, o grafo de
           dependências é isomorfo ao do gabarito (mesmo número de sub-consultas e mesmas arestas,
           independentemente da ordem em que o agente numera as sub-consultas).
    PBP    Entre as perguntas decompostas no gabarito com EM-T, fração em que todas as sub-consultas
           receberam exatamente os filtros do gabarito, sob o melhor isomorfismo. Valores sem acento
           e caixa; escalar e lista de um elemento são equivalentes; listas valem como conjuntos.
           Também se reporta a PBP por sub-consulta.
    RQ     Nota de 1 a 5 de um juiz de outra família de modelos (llm_judge, cross-family) para a
           estratégia de síntese, só nos planos que o agente decompôs. Uma resposta sem número
           conta como falha do juiz e fica fora da média.
    FPE    O agente não tem mais via rápida: ela fica no classificador de complexidade, antes dele
           (_quick_complexity_check, sem LLM). Mede-se a fração das perguntas atômicas do gabarito
           que a via rápida intercepta como SIMPLE e, como custo, a fração das decomponíveis que
           ela intercepta indevidamente.
    Planning Length  Média de sub-consultas nos planos decompostos.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\DecompositonAgent\\evaluate_decomposer.py
    venv\\Scripts\\python.exe data\\evaluation\\DecompositonAgent\\evaluate_decomposer.py --limit 5
"""
import argparse
import csv
import itertools
import json
import logging
import os
import re
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
GOLD_FILE = BASE / "gold_standard_100_itens.json"
OUTPUT_DIR = BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"


# ===================================================================
# Comparação de planos
# ===================================================================
def norm_value(value):
    if isinstance(value, (list, tuple, set)):
        items = {norm_value(v) for v in value}
        return next(iter(items)) if len(items) == 1 else frozenset(items)
    text = unicodedata.normalize("NFKD", str(value).lower().strip())
    return "".join(c for c in text if not unicodedata.combining(c))


def norm_filters(filters):
    return {str(k).lower(): norm_value(v) for k, v in (filters or {}).items()}


def best_isomorphism(predicted, gold):
    """Melhor bijeção predito -> gabarito que preserva as arestas; None se os grafos não são isomorfos."""
    if len(predicted) != len(gold):
        return None
    gold_edges = {(g["id"], d) for g in gold for d in g.get("depends_on", [])}
    best, best_score = None, -1
    for perm in itertools.permutations(range(len(gold))):
        mapping = {predicted[i]["id"]: gold[perm[i]]["id"] for i in range(len(predicted))}
        edges = {(mapping[p["id"]], mapping.get(d)) for p in predicted for d in p.get("depends_on", [])}
        if edges != gold_edges:
            continue
        score = sum(norm_filters(predicted[i].get("filters")) == norm_filters(gold[perm[i]].get("filters"))
                    for i in range(len(predicted)))
        if score > best_score:
            best, best_score = perm, score
    return best


# ===================================================================
# Juiz (G-Eval, outra família de modelos)
# ===================================================================
JUDGE_PROMPT = (
    "Você é um juiz especialista em decomposição de consultas analíticas (MAC-SQL).\n"
    "Avalie o plano gerado para a pergunta, pelos critérios:\n"
    "1. As sub-consultas factuais cobrem todos os ramos que a pergunta pede, sem ramos a mais.\n"
    "2. A etapa de síntese faz a operação pedida (comparação, razão, soma, sequência) sobre os ramos certos.\n"
    "3. As dependências entre sub-consultas estão corretas.\n\n"
    "PERGUNTA: {question}\n\nPLANO GERADO:\n{plan}\n\n"
    "Dê uma nota de 1 (falha lógica) a 5 (síntese exata). Responda apenas com o número."
)


def judge_score(judge, question, plan):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    chain = ChatPromptTemplate.from_template(JUDGE_PROMPT) | judge | StrOutputParser()
    reply = chain.invoke({"question": question, "plan": json.dumps(plan, ensure_ascii=False)})
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    match = re.search(r"\b([1-5](?:[.,]\d+)?)\b", reply)
    return float(match.group(1).replace(",", ".")) if match else None


# ===================================================================
# Execução
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description="Avalia o QueryDecompositionAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--revalidate", help="Reaplica _validate_plan aos planos de um CSV salvo (mesma saída do LLM), "
                                             "sem chamar o decompositor; o juiz roda de novo.")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    from agents import AGENT_TOOLS
    from config import llm_judge
    from utils import summarize_schema_for_prompt

    schema_summary = summarize_schema_for_prompt(json.load(open(SCHEMA_FILE, encoding="utf-8")))
    gold = json.load(open(GOLD_FILE, encoding="utf-8"))
    if args.limit:
        gold = gold[:args.limit]
    agent = AGENT_TOOLS["query_decomposer"]
    gate = AGENT_TOOLS["complexity_classifier"]

    saved = {}
    if args.revalidate:
        with open(args.revalidate, encoding="utf-8-sig") as f:
            saved = {r["id"]: json.loads(r["plano"]) for r in csv.DictReader(f)}
        gold = [item for item in gold if item["id"] in saved]

    rows = []
    for item in gold:
        error, plan = "", {}
        try:
            if args.revalidate:
                plan = agent._validate_plan(saved[item["id"]], item["params"], item["question"])
            else:
                plan = agent.execute_task(question=item["question"], params=item["params"], schema_summary=schema_summary)
        except Exception as exc:
            error = str(exc)
        if plan.get("error"):
            error = plan["error"]
        predicted = plan.get("sub_questions") or [] if plan.get("is_decomposed") else []
        gold_topology = item["gold_topology"]

        decided_right = bool(plan.get("is_decomposed")) == item["gold_is_decomposed"]
        mapping = best_isomorphism(predicted, gold_topology) if item["gold_is_decomposed"] and decided_right else None
        em_t = decided_right and (not item["gold_is_decomposed"] or mapping is not None)
        node_hits = node_total = 0
        pbp = None
        if item["gold_is_decomposed"] and em_t:
            node_total = len(gold_topology)
            node_hits = sum(norm_filters(predicted[i].get("filters")) == norm_filters(gold_topology[mapping[i]].get("filters"))
                            for i in range(node_total))
            pbp = node_hits == node_total

        rq = None
        if plan.get("is_decomposed"):
            try:
                rq = judge_score(llm_judge, item["question"], plan)
            except Exception as exc:
                logging.warning("Juiz falhou no item %s: %s", item["id"], exc)

        gate_decision = gate._quick_complexity_check(item["question"], item["params"])
        rows.append({
            "id": item["id"], "categoria": item["categoria"], "agregacao": item["gold_aggregation_type"],
            "gold_decomposta": item["gold_is_decomposed"], "decomposta": bool(plan.get("is_decomposed")),
            "EM_T": em_t, "PBP": pbp, "PBP_nos": f"{node_hits}/{node_total}" if node_total else "",
            "RQ": rq, "n_subconsultas": len(predicted), "via_rapida": gate_decision or "",
            "plano": json.dumps(plan, ensure_ascii=False, default=str), "erro": error,
        })
        print(f"{item['id']} EM-T={'S' if em_t else 'N'} PBP={'-' if pbp is None else 'S' if pbp else 'N'} RQ={rq} via_rapida={gate_decision}")

    def ratio(hits, total):
        return round(hits / total, 4) if total else None

    def block(rs):
        decomposable = [r for r in rs if r["gold_decomposta"]]
        bound = [r for r in decomposable if r["PBP"] is not None]
        scored = [r["RQ"] for r in rs if r["RQ"] is not None]
        nodes = [tuple(map(int, r["PBP_nos"].split("/"))) for r in bound]
        atomic = [r for r in rs if not r["gold_decomposta"]]
        decomposed = [r for r in rs if r["decomposta"]]
        return {
            "n": len(rs),
            "EM_T": ratio(sum(r["EM_T"] for r in rs), len(rs)),
            "PBP": ratio(sum(r["PBP"] for r in bound), len(bound)), "PBP_base": len(bound),
            "PBP_por_subconsulta": ratio(sum(h for h, _ in nodes), sum(t for _, t in nodes)),
            "RQ_media": round(sum(scored) / len(scored), 2) if scored else None, "RQ_base": len(scored),
            "Planning_Length": round(sum(r["n_subconsultas"] for r in decomposed) / len(decomposed), 2) if decomposed else None,
            "FPE_atomicas_interceptadas": ratio(sum(r["via_rapida"] == "SIMPLE" for r in atomic), len(atomic)),
            "FPE_interceptacao_indevida": ratio(sum(r["via_rapida"] == "SIMPLE" for r in decomposable), len(decomposable)),
            "Chamadas_LLM_evitadas_no_classificador": ratio(sum(bool(r["via_rapida"]) for r in rs), len(rs)),
            "Erros": sum(bool(r["erro"]) for r in rs),
        }

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["agregacao"]].append(r)
    metrics = {"Geral": block(rows), **{k: block(v) for k, v in sorted(by_type.items())}}

    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"decomposer_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"decomposer_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n" + json.dumps(metrics["Geral"], ensure_ascii=False, indent=2))
    print("\nPor tipo de agregação (EM-T / PBP):")
    for k, v in metrics.items():
        if k != "Geral":
            print(f"  {k:<9} n={v['n']:<3} EM-T={v['EM_T']}  PBP={v['PBP']} (base {v['PBP_base']})")
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


if __name__ == "__main__":
    main()
