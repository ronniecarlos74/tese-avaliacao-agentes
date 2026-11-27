"""
Avaliação do PlanRefinementAgent (métricas do Quadro 31: EM de estrutura, Reasoning Quality e
Planning Length), acrescida da taxa de correção validada.

Cada item traz um plano com exatamente um erro, o mesmo que o validador de produção
(workflow._validate_query_plan) acusaria, e o plano corrigido de referência. O script monta o estado
que o nó de validação entrega ao agente (pergunta, esquema, erro, plano e parâmetros) e chama o agente real.

Definições:
    Correção validada   O plano devolvido passa no validador de produção (rótulos, relacionamentos,
                        propriedades, agregação, objetivo e retorno). É o critério que, no fluxo, decide
                        se o plano segue ou volta ao agente.
    EM (estrutura)      O plano devolvido tem o mesmo esqueleto do gabarito, sem depender de apelidos ou
                        da ordem: mesmos trechos (Rótulo)-[TIPO]->(Rótulo), mesmos atributos filtrados
                        (Rótulo.propriedade), mesmo tipo de agregação, retorno presente e mesmos parâmetros.
    Reasoning Quality   Nota de 1 a 5 de um juiz de outra família de modelos (llm_judge) para a correção,
                        dado o erro e o plano inválido. Resposta sem número fica fora da média.
    Planning Length     Média de padrões de casamento (match_patterns) nos planos devolvidos, ao lado da
                        média do gabarito: mede se o agente repara o plano ou o reconstrói.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\8-PlanRefinement\\eval_PlanRefinement.py
    venv\\Scripts\\python.exe data\\evaluation\\8-PlanRefinement\\eval_PlanRefinement.py --limit 3
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
GOLD_FILE = BASE / "gold_standard_plan_refinement.json"
OUTPUT_DIR = BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"


def skeleton(plan):
    """Esqueleto do plano sem apelidos: trechos rótulo-tipo-rótulo, atributos filtrados e agregação."""
    patterns = [str(p) for p in plan.get("match_patterns") or []]
    alias = dict(re.findall(r"\((\w+):(\w+)", " ".join(patterns)))
    edges, nodes = set(), set(alias.values())
    for pattern in patterns:
        # Lookahead: num caminho encadeado '(s)-[:A]->(l)-[:B]->(r)' o nó do meio pertence às duas arestas.
        for a1, rel, a2 in re.findall(r"(?=\((\w+)(?::\w+)?\)\s*<?-\[\w*:(\w+)\]->?\s*\((\w+)(?::\w+)?\))", pattern):
            edges.add((alias.get(a1, a1), rel, alias.get(a2, a2)))
    filtered = set()
    for clause in plan.get("where_clauses") or []:
        clause = re.sub(r"'[^']*'|\"[^\"]*\"", "", str(clause))
        filtered |= {f"{alias[a]}.{p}" for a, p in re.findall(r"\b(\w+)\.(\w+)\b", clause) if a in alias}
    aggregation = str(plan.get("aggregation_type") or "NONE").upper()
    # Retorno e parâmetros entram no esqueleto: há erros só neles ('return_values' vazio), e sem isso
    # devolver o plano inválido intacto contaria como acerto.
    has_return = bool(plan.get("return_values"))
    params = frozenset(str(p).lstrip("$") for p in plan.get("params_used") or [])
    return frozenset(edges) or frozenset(nodes), frozenset(filtered), aggregation, has_return, params


JUDGE_PROMPT = (
    "Você audita a autocorreção de planos de consulta a um banco de grafos.\n"
    "PERGUNTA: {question}\nERRO DO VALIDADOR: {error}\nPLANO INVÁLIDO: {invalid}\nPLANO CORRIGIDO: {corrected}\n\n"
    "Critérios: (1) o erro apontado foi resolvido; (2) a correção respeita o esquema; "
    "(3) os filtros e o objetivo da pergunta foram preservados, sem filtros a mais.\n"
    "Dê uma nota de 1 (falha) a 5 (correção perfeita). Responda apenas com o número."
)


def judge(llm_judge, item, corrected):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    chain = ChatPromptTemplate.from_template(JUDGE_PROMPT) | llm_judge | StrOutputParser()
    reply = chain.invoke({"question": item["question"], "error": item["error"],
                          "invalid": json.dumps(item["invalid_plan"], ensure_ascii=False),
                          "corrected": json.dumps(corrected, ensure_ascii=False)})
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    match = re.search(r"\b([1-5](?:[.,]\d+)?)\b", reply)
    return float(match.group(1).replace(",", ".")) if match else None


def main():
    parser = argparse.ArgumentParser(description="Avalia o PlanRefinementAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--rescore", help="Recalcula validade e EM de um CSV salvo com o gabarito atual, sem chamar o agente "
                                          "nem o juiz (a nota do juiz é mantida).")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
    from agents import AGENT_TOOLS
    from config import llm_judge
    from utils import summarize_schema_for_prompt

    schema = json.load(open(SCHEMA_FILE, encoding="utf-8"))
    schema_str = summarize_schema_for_prompt(schema)
    gold = json.load(open(GOLD_FILE, encoding="utf-8"))
    if args.limit:
        gold = gold[:args.limit]
    agent = AGENT_TOOLS["plan_refiner"]

    rows = []
    if args.rescore:
        with open(args.rescore, encoding="utf-8-sig") as f:
            saved = {r["id"]: r for r in csv.DictReader(f)}
        for item in [i for i in gold if i["id"] in saved]:
            r = dict(saved[item["id"]])
            corrected = json.loads(r["plano_corrigido"])
            validation = workflow._validate_query_plan(corrected, schema) if corrected else {"is_valid": False, "errors": ["sem plano"]}
            r.update({"corrigido_valido": validation["is_valid"], "erros_restantes": json.dumps(validation["errors"], ensure_ascii=False),
                      "EM_estrutura": bool(corrected) and skeleton(corrected) == skeleton(item["gold_corrected_plan"]),
                      "RQ": float(r["RQ"]) if r["RQ"] else None,
                      "padroes_corrigido": int(r["padroes_corrigido"]),
                      "padroes_gabarito": len(item["gold_corrected_plan"].get("match_patterns") or [])})
            rows.append(r)
        gold = []  # nada a executar

    for item in gold:
        params = {str(p).lstrip("$"): "valor" for p in item["invalid_plan"].get("params_used") or []}
        state = {"question": item["question"], "schema_str_for_prompt": schema_str, "error": item["error"],
                 "query_plan": item["invalid_plan"], "params": params}
        corrected, error = None, ""
        try:
            corrected = agent.execute_task(state)
        except Exception as exc:
            error = str(exc)
        corrected = corrected or {}
        validation = workflow._validate_query_plan(corrected, schema) if corrected else {"is_valid": False, "errors": ["sem plano"]}
        em = bool(corrected) and skeleton(corrected) == skeleton(item["gold_corrected_plan"])
        rq = None
        if corrected:
            try:
                rq = judge(llm_judge, item, corrected)
            except Exception as exc:
                logging.warning("Juiz falhou no item %s: %s", item["id"], exc)
        rows.append({
            "id": item["id"], "categoria": item["category"], "corrigido_valido": validation["is_valid"],
            "erros_restantes": json.dumps(validation["errors"], ensure_ascii=False), "EM_estrutura": em, "RQ": rq,
            "padroes_corrigido": len(corrected.get("match_patterns") or []),
            "padroes_gabarito": len(item["gold_corrected_plan"].get("match_patterns") or []),
            "plano_corrigido": json.dumps(corrected, ensure_ascii=False), "falha": error,
        })
        print(f"{item['id']} válido={'S' if validation['is_valid'] else 'N'} EM={'S' if em else 'N'} RQ={rq}")

    def block(rs):
        scored = [r["RQ"] for r in rs if r["RQ"] is not None]
        return {
            "n": len(rs),
            "Correcao_validada": round(sum(r["corrigido_valido"] for r in rs) / len(rs), 4),
            "EM_estrutura": round(sum(r["EM_estrutura"] for r in rs) / len(rs), 4),
            "RQ_media": round(sum(scored) / len(scored), 2) if scored else None, "RQ_base": len(scored),
            "Planning_Length": round(sum(r["padroes_corrigido"] for r in rs) / len(rs), 2),
            "Planning_Length_gabarito": round(sum(r["padroes_gabarito"] for r in rs) / len(rs), 2),
            "Falhas": sum(bool(r["falha"]) for r in rs),
        }

    by_category = defaultdict(list)
    for r in rows:
        by_category[r["categoria"]].append(r)
    metrics = {"Geral": block(rows), **{k: block(v) for k, v in sorted(by_category.items())}}

    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"planrefinement_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"planrefinement_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


if __name__ == "__main__":
    main()
