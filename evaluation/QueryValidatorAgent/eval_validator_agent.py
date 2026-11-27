"""
Avaliação do QueryValidatorAgent (Quadro 31: Acurácia, Negative Rejection, Sensibilidade e Falsa Rejeição).

O validador roda depois do CypherLint e antes da execução: recebe a pergunta, o plano lógico, a consulta e os parâmetros e
diz se a consulta implementa o plano. O gabarito (build_gold_validator.py) traz 200 consultas de referência
auditadas, que devem passar, e 100 mutantes com desvios do plano, que devem ser barrados.

Decisão, como o roteador do fluxo a lê (validation_node):
    barrada   veredito 'falha' (a consulta volta para correção);
    segue     'sucesso', ou 'indisponivel' quando o juiz não responde (contado à parte).

Definições:
    Negative Rejection   mutantes barrados / mutantes
    Sensibilidade        corretas que seguem / corretas
    Falsa Rejeição       corretas barradas / corretas
    Acurácia             acertos / total

Distribuição real (--candidatos): roda o validador sobre as consultas que o gerador produziu na avaliação do
QueryPlanRanker, já marcadas como certas ou erradas pelo gabarito.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\QueryValidatorAgent\\eval_validator_agent.py
    venv\\Scripts\\python.exe data\\evaluation\\QueryValidatorAgent\\eval_validator_agent.py --limit 10
    venv\\Scripts\\python.exe data\\evaluation\\QueryValidatorAgent\\eval_validator_agent.py --candidatos data\\evaluation\\QueryPlanRanker\\output\\ranker_results_100_final_input.csv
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
GOLD = BASE / "gold_standard_validator.json"
OUTPUT_DIR = BASE / "output"


def judge(agent, question, plan, query, params):
    t0 = time.time()
    out = agent.execute_task(reasoning_plan=plan, query=query, params=params, question=question)
    verdict = str(out.get("veredito", "")).strip().lower()
    return verdict, str(out.get("motivo", "")), (time.time() - t0) * 1000


def is_blocked(verdict):
    # Mesma leitura do validation_node.
    return verdict in {"falha", "fail", "failure", "reprovado", "invalido", "inválido"}


def p95(values):
    return round(sorted(values)[int(0.95 * (len(values) - 1))], 1) if values else None


def main():
    parser = argparse.ArgumentParser(description="Avalia o QueryValidatorAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    parser.add_argument("--candidatos", help="CSV de resultados do QueryPlanRanker: avalia o validador nas consultas geradas.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
    agent = AGENT_TOOLS["validator"]
    if args.candidatos:
        return real_distribution(agent, args.candidatos)

    gold = json.load(open(GOLD, encoding="utf-8"))
    if args.ids:
        gold = [x for x in gold if x["id"] in args.ids]
    if args.limit:
        gold = gold[:args.limit]
    rows = []
    for item in gold:
        verdict, reason, latency = judge(agent, item["question"], item["reasoning_plan"], item["query"], item["params"])
        blocked = is_blocked(verdict)
        rows.append({"id": item["id"], "classe": item["classe"], "deve_barrar": item["deve_barrar"], "veredito": verdict,
                     "barrada": blocked, "acerto": blocked == item["deve_barrar"], "latencia_ms": round(latency, 1),
                     "defeito": item["defeito"], "motivo": reason[:400], "query": item["query"]})
        print(f"{item['id']:<40} {'barrar' if item['deve_barrar'] else 'seguir'} -> {verdict:<12}"
              f"{'' if rows[-1]['acerto'] else '  <-- ERRO'}", flush=True)

    bad = [r for r in rows if r["deve_barrar"]]
    good = [r for r in rows if not r["deve_barrar"]]
    tn, fr = sum(r["barrada"] for r in bad), sum(r["barrada"] for r in good)
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["classe"]].append(r)
    lat = [r["latencia_ms"] for r in rows]
    metrics = {
        "total": len(rows), "corretas": len(good), "mutantes": len(bad),
        "Matriz": {"TP_corretas_aprovadas": len(good) - fr, "TN_mutantes_barrados": tn,
                   "FP_falsos_aceites": len(bad) - tn, "FN_falsas_rejeicoes": fr},
        "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
        "Negative_Rejection": round(100 * tn / len(bad), 2) if bad else None,
        "Sensibilidade": round(100 * (len(good) - fr) / len(good), 2) if good else None,
        "Falsa_Rejeicao": round(100 * fr / len(good), 2) if good else None,
        "Juiz_indisponivel": sum(r["veredito"] == "indisponivel" for r in rows),
        "Por_classe": {k: {"n": len(v), "barradas": sum(r["barrada"] for r in v)} for k, v in sorted(by_class.items())},
        "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": p95(lat),
        "Erros": [{"id": r["id"], "veredito": r["veredito"], "motivo": r["motivo"][:200]} for r in rows if not r["acerto"]],
    }
    save(rows, metrics, "validator")


def real_distribution(agent, path):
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
                verdict, reason, latency = judge(agent, item["question"], item["reasoning_plan"], query, item["params"])
                rows.append({"id": r["id"], "temperatura": t, "certa": r[f"acertos_t{t}"] == "1", "veredito": verdict,
                             "barrada": is_blocked(verdict), "latencia_ms": round(latency, 1), "motivo": reason[:400], "query": query})
                print(f"{r['id']} t={t} {'certa ' if rows[-1]['certa'] else 'errada'} -> {verdict}", flush=True)
    wrong = [r for r in rows if not r["certa"]]
    right = [r for r in rows if r["certa"]]
    metrics = {"consultas": len(rows), "erradas": len(wrong), "certas": len(right),
               "Erradas_barradas": sum(r["barrada"] for r in wrong), "Certas_barradas": sum(r["barrada"] for r in right),
               "Juiz_indisponivel": sum(r["veredito"] == "indisponivel" for r in rows),
               "Motivos": [{"id": r["id"], "t": r["temperatura"], "certa": r["certa"], "motivo": r["motivo"][:200]}
                           for r in rows if r["barrada"]]}
    save(rows, metrics, "validator_candidatos")


def save(rows, metrics, prefix):
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"{prefix}_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"{prefix}_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
