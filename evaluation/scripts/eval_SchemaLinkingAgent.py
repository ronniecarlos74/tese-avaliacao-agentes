"""
Avaliação do SchemaLinkingAgent (seção 8.4): Context Recall, Context Relevance, cobertura e tamanho do subesquema.

A pergunta passa pelo schema_linking_node do workflow com o esquema completo do banco (generate_full_schema, o mesmo
que o servidor carrega). O nó chama o agente registrado em AGENT_TOOLS e depois aplica as expansões do fluxo (o nó Dia
nas séries temporais e os rótulos do léxico). Medem-se as duas saídas: a do agente e a do nó, que é o que o
planejador recebe.

Gabarito (build_gold_schema_linker.py): para cada uma das 100 perguntas da avaliação de ponta a ponta, os rótulos e as
triplas de relação da consulta Cypher que a responde.

Por item, sobre os rótulos:
    Context Recall      rótulos do gabarito presentes no subesquema / rótulos do gabarito
    Context Relevance   rótulos do gabarito presentes no subesquema / rótulos do subesquema (precisão)
    Cobertura           1 se todos os rótulos do gabarito estão no subesquema (o antigo 'Hit')
    Exato               1 se o subesquema tem exatamente os rótulos do gabarito
e, sobre as relações, Recall de triplas: triplas da consulta presentes entre as relações do subesquema.
Médias por item (macro) e somas sobre todos os itens (micro). Um erro do agente cai no esquema completo, e o item
entra nas médias assim mesmo, marcado em 'esquema_completo'.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_SchemaLinkingAgent.py
"""
import argparse
import contextlib
import copy
import csv
import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "evaluation" / "4-SchemaLinker"
GOLD = BASE / "input" / "gold_standard_schema_linker.json"
OUTPUT_DIR = BASE / "output"


def score(gold_labels, gold_triples, schema):
    pred = {n["label"] for n in schema.get("nodes", [])}
    rels = {(r["start"], r["type"], r["end"]) for r in schema.get("relationships", [])}
    tp = len(gold_labels & pred)
    return {"pred": sorted(pred), "n_pred": len(pred), "tp": tp,
            "recall": tp / len(gold_labels), "precision": tp / len(pred) if pred else 0.0,
            "cobertura": gold_labels <= pred, "exato": gold_labels == pred,
            "triplas_ok": len(gold_triples & rels), "triplas_total": len(gold_triples),
            "faltando": sorted(gold_labels - pred)}


def aggregate(rows, key):
    s = [r[key] for r in rows]
    n = len(s)
    macro_r = sum(x["recall"] for x in s) / n
    macro_p = sum(x["precision"] for x in s) / n
    gold_total = sum(len(r["gold_labels"]) for r in rows)
    return {"Context_Recall": round(100 * macro_r, 2), "Context_Relevance": round(100 * macro_p, 2),
            "F1": round(100 * (2 * macro_r * macro_p / (macro_r + macro_p) if macro_r + macro_p else 0), 2),
            "Recall_micro": round(100 * sum(x["tp"] for x in s) / gold_total, 2),
            "Relevance_micro": round(100 * sum(x["tp"] for x in s) / sum(x["n_pred"] for x in s), 2),
            "Cobertura": f"{sum(x['cobertura'] for x in s)}/{n}", "Exato": f"{sum(x['exato'] for x in s)}/{n}",
            "Recall_triplas": round(100 * sum(x["triplas_ok"] for x in s) / max(1, sum(x["triplas_total"] for x in s)), 2),
            "Rotulos_por_subesquema": round(sum(x["n_pred"] for x in s) / n, 2),
            "Rotulos_por_gabarito": round(gold_total / n, 2)}


def main():
    parser = argparse.ArgumentParser(description="Avalia o SchemaLinkingAgent pelo nó do workflow.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
        from config import neo4j_driver, NEO4J_DATABASE, MODEL_NAME_FULL
        from utils import generate_full_schema
    full_schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    n_full = len(full_schema["nodes"])
    agent = workflow.AGENT_TOOLS["schema_linker"]
    seen = {}
    real_execute = agent.execute_task

    def recording_execute(*a, **k):  # grava a saída do agente antes das expansões do nó
        seen["schema"] = real_execute(*a, **k)
        return seen["schema"]

    agent.execute_task = recording_execute

    gold = json.load(open(GOLD, encoding="utf-8"))
    if args.ids:
        gold = [g for g in gold if g["id"] in args.ids]
    rows = []
    for g in gold:
        gl, gt = set(g["expected_labels"]), {tuple(t) for t in g["expected_triples"]}
        seen.clear()
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            out = workflow.schema_linking_node({"question": g["question"], "live_schema": copy.deepcopy(full_schema)})
        latency = (time.time() - t0) * 1000
        a = score(gl, gt, seen.get("schema") or {})
        nd = score(gl, gt, out.get("filtered_schema_json") or {})
        rows.append({"id": g["id"], "dificuldade": g["dificuldade"], "gold_labels": sorted(gl), "agente": a, "no": nd,
                     "esquema_completo": a["n_pred"] == n_full, "latencia_ms": round(latency, 1), "pergunta": g["question"]})
        print(f"{g['id']:<5} recall {nd['recall']:.2f} precisão {nd['precision']:.2f} |sub|={nd['n_pred']:>2} "
              f"|gab|={len(gl)}{'  faltam ' + ', '.join(nd['faltando']) if nd['faltando'] else ''}", flush=True)

    by_level = {}
    for lvl in ("Simples", "Moderada", "Complexa"):
        sub = [r for r in rows if r["dificuldade"] == lvl]
        if sub:
            by_level[lvl] = aggregate(sub, "no")
    lat = sorted(r["latencia_ms"] for r in rows)
    metrics = {"modelo": MODEL_NAME_FULL, "total": len(rows), "rotulos_no_esquema": n_full,
               "Agente": aggregate(rows, "agente"), "No_workflow": aggregate(rows, "no"), "No_por_dificuldade": by_level,
               "Esquema_completo_por_erro": sum(r["esquema_completo"] for r in rows),
               "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
               "Itens_sem_cobertura": [{"id": r["id"], "faltam": r["no"]["faltando"], "pergunta": r["pergunta"]}
                                       for r in rows if not r["no"]["cobertura"]]}
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    flat = [{"id": r["id"], "dificuldade": r["dificuldade"], "gabarito": "; ".join(r["gold_labels"]),
             "agente": "; ".join(r["agente"]["pred"]), "no": "; ".join(r["no"]["pred"]),
             "recall_no": round(r["no"]["recall"], 3), "precisao_no": round(r["no"]["precision"], 3),
             "cobertura_no": r["no"]["cobertura"], "faltam_no": "; ".join(r["no"]["faltando"]),
             "recall_agente": round(r["agente"]["recall"], 3), "precisao_agente": round(r["agente"]["precision"], 3),
             "triplas_no": f"{r['no']['triplas_ok']}/{r['no']['triplas_total']}", "esquema_completo": r["esquema_completo"],
             "latencia_ms": r["latencia_ms"], "pergunta": r["pergunta"]} for r in rows]
    with open(OUTPUT_DIR / f"schema_linker_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    json.dump(metrics, open(OUTPUT_DIR / f"schema_linker_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
