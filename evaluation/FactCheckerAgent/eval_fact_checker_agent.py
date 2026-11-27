"""
Avaliação do FactCheckerAgent (Quadro 31: Acurácia, Negative Rejection, Sensibilidade e Falsa Rejeição).

O FactChecker roda depois da síntese, quando a confiança fica abaixo de 0,75: recebe os dados que a consulta
devolveu, a resposta do AnalysisAgent, a consulta e os filtros que ela usou, e diz se o texto é fiel aos dados.
O gabarito (build_gold_fact_checker.py) traz as 105 respostas reais da avaliação do AnalysisAgent, que devem passar
(salvo a QPR-032, erro natural), e 100 mutantes com erros factuais injetados, que devem ser barrados.

Decisão, como o fact_check_node a lê:
    barrada   is_factual false com problemas apontados (a resposta é refeita);
    segue     is_factual true, ou juiz indisponível (o agente devolve true com 'Fallback técnico'), contado à parte.

Para comparação, a coluna 'deterministica' marca as respostas com algum número sem origem nos dados
(utils.ungrounded_numbers), a verificação sem LLM que o AnalysisAgent já aplica.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\FactCheckerAgent\\eval_fact_checker_agent.py
    venv\\Scripts\\python.exe data\\evaluation\\FactCheckerAgent\\eval_fact_checker_agent.py --limit 10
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
GOLD = BASE / "gold_standard_fact_checker.json"
OUTPUT_DIR = BASE / "output"


def main():
    parser = argparse.ArgumentParser(description="Avalia o FactCheckerAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    parser.add_argument("--rescore", help="CSV salvo: reaproveita os vereditos e recalcula as métricas com os rótulos atuais do gabarito.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from utils import ungrounded_numbers
    agent = AGENT_TOOLS["fact_checker"]

    gold = json.load(open(GOLD, encoding="utf-8"))
    saved = {}
    if args.rescore:  # os ids mudam de prefixo (OK-/NAT-) quando um item vira erro natural: casa pela origem e classe
        with open(args.rescore, encoding="utf-8-sig") as f:
            saved = {r["id"].split("-", 1)[1] if r["id"].startswith(("OK-", "NAT-")) else r["id"]: r for r in csv.DictReader(f)}
    if args.ids:
        gold = [x for x in gold if x["id"] in args.ids]
    if args.limit:
        gold = gold[:args.limit]
    rows = []
    for item in gold:
        key = item["id"].split("-", 1)[1] if item["id"].startswith(("OK-", "NAT-")) else item["id"]
        if key in saved:
            old = saved[key]
            blocked, unavailable = old["barrada"] == "True", old["indisponivel"] == "True"
            latency, issues_text = float(old["latencia_ms"]), old["problemas"]
        else:
            t0 = time.time()
            out = agent.execute_task(results=item["results"], analysis=item["analysis"], query=item["query"], params=item["params"])
            latency = (time.time() - t0) * 1000
            issues = out.get("issues_found") or []
            issues_text = "; ".join(str(i) for i in issues) if isinstance(issues, list) else str(issues)
            unavailable = "Fallback técnico" in issues_text
            blocked = out.get("is_factual") is False and bool(issues)  # mesma leitura do fact_check_node
        rows.append({"id": item["id"], "classe": item["classe"], "estrato": item["estrato"], "deve_barrar": item["deve_barrar"],
                     "barrada": blocked, "acerto": blocked == item["deve_barrar"], "indisponivel": unavailable,
                     "deterministica": bool(ungrounded_numbers(item["analysis"], item["results"], item["params"], item["question"])),
                     "latencia_ms": round(latency, 1), "defeito": item["defeito"], "problemas": issues_text[:400]})
        print(f"{item['id']:<44} {'barrar' if item['deve_barrar'] else 'seguir'} -> {'barrou' if blocked else 'seguiu'}"
              f"{'' if rows[-1]['acerto'] else '  <-- ERRO'}", flush=True)

    bad = [r for r in rows if r["deve_barrar"]]
    good = [r for r in rows if not r["deve_barrar"]]
    tn, fr = sum(r["barrada"] for r in bad), sum(r["barrada"] for r in good)
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["classe"]].append(r)
    lat = sorted(r["latencia_ms"] for r in rows)
    metrics = {
        "total": len(rows), "fieis": len(good), "com_erro": len(bad),
        "Matriz": {"TP_fieis_aprovadas": len(good) - fr, "TN_erros_barrados": tn,
                   "FP_falsos_aceites": len(bad) - tn, "FN_falsas_rejeicoes": fr},
        "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
        "Negative_Rejection": round(100 * tn / len(bad), 2) if bad else None,
        "Sensibilidade": round(100 * (len(good) - fr) / len(good), 2) if good else None,
        "Falsa_Rejeicao": round(100 * fr / len(good), 2) if good else None,
        "Juiz_indisponivel": sum(r["indisponivel"] for r in rows),
        "Por_classe": {k: {"n": len(v), "barradas_agente": sum(r["barrada"] for r in v),
                           "barradas_deterministica": sum(r["deterministica"] for r in v)} for k, v in sorted(by_class.items())},
        "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "Erros": [{"id": r["id"], "problemas": r["problemas"][:200]} for r in rows if not r["acerto"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"fact_checker_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"fact_checker_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
