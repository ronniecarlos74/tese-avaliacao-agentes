"""
Avaliação do SanityCheckAgent (Quadro 31: Acurácia, Negative Rejection, Falso Aceite e Falsa Rejeição).

O SanityCheck roda depois da execução, com o resultado real da consulta. Cada item do gabarito
(build_gold_sanity.py) é executado no Neo4j e o resultado vai ao agente real com os parâmetros e o plano.
Itens com produto cartesiano não são executados (podem ter bilhões de linhas): o agente os julga pelo
EXPLAIN antes de olhar o resultado, como no fluxo. Itens de governança também não, pela mesma razão.

Decisão, como o roteador do fluxo a lê:
    barrada   o agente reprova e a consulta volta para correção (erro sem 'DIAGNÓSTICO SOTA');
    segue     o agente aprova, ou reprova com 'DIAGNÓSTICO SOTA' (vazio explicado), que vai direto para
              a resposta ao usuário.

Definições:
    Negative Rejection   defeituosas barradas / defeituosas
    Falso Aceite         defeituosas que seguem / defeituosas
    Falsa Rejeição       corretas barradas / corretas (inclui as de resposta zero legítima)
    Acurácia             acertos / total

Distribuição real (--candidatos): roda o agente sobre as consultas que o gerador produziu na avaliação do
QueryPlanRanker, executadas no banco e já marcadas como certas ou erradas pelo gabarito.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\SanityCheck\\eval_sanity_check.py
    venv\\Scripts\\python.exe data\\evaluation\\SanityCheck\\eval_sanity_check.py --candidatos data\\evaluation\\QueryPlanRanker\\output\\ranker_results_X.csv
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
GOLD = BASE / "gold_standard_sanity.json"
OUTPUT_DIR = BASE / "output"
NOT_EXECUTED = {"produto_cartesiano", "governanca"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import agents
        from config import neo4j_driver
        from utils import execute_cypher_query
    agent = agents.SanityCheckAgent("SanityCheck_Eval")
    parser = argparse.ArgumentParser(description="Avalia o SanityCheckAgent.")
    parser.add_argument("--candidatos", help="CSV de resultados do QueryPlanRanker: avalia o agente nas consultas geradas.")
    args = parser.parse_args()
    if args.candidatos:
        return real_distribution(agent, neo4j_driver, execute_cypher_query, args.candidatos)
    gold = json.load(open(GOLD, encoding="utf-8"))

    rows = []
    for item in gold:
        results = []
        if item["classe"] not in NOT_EXECUTED:
            executed = execute_cypher_query(neo4j_driver, item["query"], item["params"])
            results = executed.get("response") or []
        t0 = time.time()
        out = agent.execute_task(item["query"], results, {}, item["params"], item["reasoning_plan"])
        latency = (time.time() - t0) * 1000
        error = out.get("error") or ""
        blocked = not out.get("is_sane") and "DIAGNÓSTICO SOTA" not in error
        rows.append({"id": item["id"], "classe": item["classe"], "deve_barrar": item["deve_barrar"], "barrada": blocked,
                     "acerto": blocked == item["deve_barrar"], "linhas": len(results), "latencia_ms": round(latency, 1),
                     "motivo": error[:300], "query": item["query"], "params": json.dumps(item["params"], ensure_ascii=False)})
        print(f"{item['id']:<44} {'barrar' if item['deve_barrar'] else 'seguir'} -> {'barrou' if blocked else 'seguiu'}"
              f"{'' if rows[-1]['acerto'] else '  <-- ERRO'}")

    bad = [r for r in rows if r["deve_barrar"]]
    good = [r for r in rows if not r["deve_barrar"]]
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["classe"]].append(r)
    tp, fr = sum(r["barrada"] for r in bad), sum(r["barrada"] for r in good)
    metrics = {
        "total": len(rows), "corretas": len(good), "defeituosas": len(bad),
        "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
        "Negative_Rejection": round(100 * tp / len(bad), 2),
        "Falso_Aceite": {"percentual": round(100 * (len(bad) - tp) / len(bad), 2), "ocorrencias": len(bad) - tp},
        "Falsa_Rejeicao": {"percentual": round(100 * fr / len(good), 2), "ocorrencias": fr},
        "Por_classe": {k: {"n": len(v), "barradas": sum(r["barrada"] for r in v)} for k, v in sorted(by_class.items())},
        "Latencia_media_ms": round(sum(r["latencia_ms"] for r in rows) / len(rows), 1),
        "Erros": [{"id": r["id"], "motivo": r["motivo"][:200]} for r in rows if not r["acerto"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"sanity_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"sanity_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


def real_distribution(agent, driver, execute, path):
    source = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
    gold = {x["id"]: x for x in json.load(open(source, encoding="utf-8"))}
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            item = gold[r["id"]]
            for t in ("0.0", "0.4", "0.8"):
                query = r.get(f"consulta_t{t}")
                if not query:
                    continue
                executed = execute(driver, query, item["params"])
                if executed.get("error"):
                    continue  # no fluxo, erro de execução vai ao diagnosticador antes do SanityCheck
                out = agent.execute_task(query, executed.get("response") or [], {}, item["params"], item["reasoning_plan"])
                error = out.get("error") or ""
                rows.append({"id": r["id"], "temperatura": t, "certa": r[f"acertos_t{t}"] == "1",
                             "barrada": not out.get("is_sane") and "DIAGNÓSTICO SOTA" not in error, "motivo": error[:300], "query": query})
    wrong = [r for r in rows if not r["certa"]]
    right = [r for r in rows if r["certa"]]
    metrics = {"consultas": len(rows), "erradas": len(wrong), "certas": len(right),
               "Erradas_barradas": sum(r["barrada"] for r in wrong), "Certas_barradas": sum(r["barrada"] for r in right),
               "Motivos": [{"id": r["id"], "t": r["temperatura"], "certa": r["certa"], "motivo": r["motivo"][:160]} for r in rows if r["barrada"]]}
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json.dump(metrics, open(OUTPUT_DIR / f"sanity_candidatos_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
