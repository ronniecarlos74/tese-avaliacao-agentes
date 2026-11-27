"""
Avaliação do CypherLint (Quadro 31: Acurácia, Negative Rejection, Falso Aceite e Falsa Rejeição).

Avalia a barreira como ela roda no fluxo: o nó cypher_lint_node, que aplica as regras do CypherLintAgent
e as conferências antes da execução (EXPLAIN no Neo4j: sintaxe, rótulos, relações e propriedades fora do
banco, propriedade no rótulo errado, produto cartesiano no plano; média com fan-out; contrato de proporção).
Uma consulta é barrada quando o nó devolve erro, o que no fluxo a manda de volta ao gerador. Não usa LLM.

Gabarito (build_gold_lint.py): 100 consultas corretas, do gabarito auditado do QueryPlanRanker, e 100
mutantes com um defeito injetado cada, em oito classes.

Definições:
    Negative Rejection   defeituosas barradas / defeituosas
    Falso Aceite         defeituosas aprovadas / defeituosas
    Falsa Rejeição       corretas barradas / corretas
    Acurácia             (defeituosas barradas + corretas aprovadas) / total
    Detecção por classe  barradas / mutantes da classe; avisos sem bloqueio (MEDIUM/LOW) à parte

Distribuição real (--candidatos): roda a mesma barreira sobre as consultas que o gerador produziu na
avaliação do QueryPlanRanker (três candidatas por pergunta), já marcadas como certas ou erradas pelo
gabarito. Mede quantas consultas erradas de verdade a barreira segura e quantas certas ela devolve.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\CypherLint\\eval_CypherLint.py
    venv\\Scripts\\python.exe data\\evaluation\\CypherLint\\eval_CypherLint.py --candidatos data\\evaluation\\QueryPlanRanker\\output\\ranker_results_X.csv
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
GOLD = BASE / "cypher_lint_gold_standard.json"
OUTPUT_DIR = BASE / "output"
SCHEMA = ROOT / "data" / "dicionario" / "nl2cypher_schema.json"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow

    schema = json.load(open(SCHEMA, encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Avalia a barreira do CypherLint.")
    parser.add_argument("--candidatos", help="CSV de resultados do QueryPlanRanker: avalia a barreira nas consultas geradas.")
    args = parser.parse_args()
    if args.candidatos:
        return real_distribution(workflow, schema, args.candidatos)
    gold = json.load(open(GOLD, encoding="utf-8"))
    rows = []
    for item in gold:
        state = {"query": item["query"], "params": dict(item["params"]), "question": item["question"],
                 "reasoning_plan": item["reasoning_plan"], "live_schema": schema, "attempts": 0}
        with contextlib.redirect_stdout(io.StringIO()):
            out = workflow.cypher_lint_node(state)
        warnings = (out.get("cypher_lint_result") or {}).get("warnings") or []
        blocked = bool(out.get("error"))
        rows.append({
            "id": item["id"], "classe": item["classe"], "deve_barrar": item["deve_barrar"], "barrada": blocked,
            "acerto": blocked == item["deve_barrar"],
            "avisos": len([w for w in warnings if str(w.get("severity")) in ("MEDIUM", "LOW")]),
            "motivo": (out.get("error") or "")[:400], "query": item["query"],
        })
        print(f"{item['id']:<36} esperado={'barrar' if item['deve_barrar'] else 'passar'} "
              f"{'barrou' if blocked else 'passou'} {'' if rows[-1]['acerto'] else '<-- ERRO'}")

    bad = [r for r in rows if r["deve_barrar"]]
    good = [r for r in rows if not r["deve_barrar"]]
    tp, fn_bad = sum(r["barrada"] for r in bad), sum(not r["barrada"] for r in bad)
    fr = sum(r["barrada"] for r in good)
    by_class = defaultdict(list)
    for r in bad:
        by_class[r["classe"]].append(r)
    metrics = {
        "total": len(rows), "corretas": len(good), "defeituosas": len(bad),
        "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
        "Negative_Rejection": round(100 * tp / len(bad), 2),
        "Falso_Aceite": {"percentual": round(100 * fn_bad / len(bad), 2), "ocorrencias": fn_bad},
        "Falsa_Rejeicao": {"percentual": round(100 * fr / len(good), 2), "ocorrencias": fr},
        "Defeituosas_barradas": tp, "Corretas_aprovadas": len(good) - fr,
        "Deteccao_por_classe": {k: {"barradas": sum(r["barrada"] for r in v), "n": len(v),
                                    "aprovadas_com_aviso": sum((not r["barrada"]) and r["avisos"] > 0 for r in v)}
                                for k, v in sorted(by_class.items())},
        "Corretas_barradas": [{"id": r["id"], "motivo": r["motivo"]} for r in good if r["barrada"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"cypherlint_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"cypherlint_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


def real_distribution(workflow, schema, path):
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
                state = {"query": query, "params": dict(item["params"]), "question": item["question"],
                         "reasoning_plan": item["reasoning_plan"], "live_schema": schema, "attempts": 0}
                with contextlib.redirect_stdout(io.StringIO()):
                    out = workflow.cypher_lint_node(state)
                error = out.get("error") or ""
                rows.append({"id": r["id"], "temperatura": t, "certa": r[f"acertos_t{t}"] == "1", "barrada": bool(error),
                             "motivo": "contrato de proporção" if "proporção" in error else ("estrutura" if error else ""),
                             "erro": error[:400], "query": query})
    wrong = [r for r in rows if not r["certa"]]
    right = [r for r in rows if r["certa"]]
    metrics = {
        "consultas": len(rows), "erradas": len(wrong), "certas": len(right),
        "Erradas_barradas": {"n": sum(r["barrada"] for r in wrong), "percentual": round(100 * sum(r["barrada"] for r in wrong) / max(1, len(wrong)), 2),
                             "por_motivo": {m: sum(r["motivo"] == m for r in wrong) for m in ("contrato de proporção", "estrutura")}},
        "Certas_barradas": {"n": sum(r["barrada"] for r in right), "percentual": round(100 * sum(r["barrada"] for r in right) / max(1, len(right)), 2),
                            "por_motivo": {m: sum(r["motivo"] == m for r in right) for m in ("contrato de proporção", "estrutura")}},
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"cypherlint_candidatos_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"cypherlint_candidatos_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
