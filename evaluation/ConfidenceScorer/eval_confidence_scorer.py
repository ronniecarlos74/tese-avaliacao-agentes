"""
Avaliação do ConfidenceScorerAgent: a nota de confiança como porta do FactChecker.

No fluxo, o confidence_node dá uma nota de 0 a 1 à resposta do AnalysisAgent, com a pergunta, o plano, a consulta,
os filtros e os dados; abaixo de 0,75, a resposta vai ao FactCheckerAgent, que pode barrá-la e mandar refazer. Uma
resposta errada com nota alta escapa da checagem.

Gabarito: os 205 itens do gabarito do FactCheckerAgent (build_gold_fact_checker.py), 103 respostas reais do
AnalysisAgent sem erro e 102 com erro (2 erros naturais e 100 mutantes: número alterado, linhas trocadas, filtro
trocado no texto, afirmação inventada, casos inventados sobre dados vazios), com o plano de referência do gabarito do
QueryPlanRanker para cada pergunta.

    Encaminhamento dos erros   respostas com erro com nota < 0,75 (vão ao FactChecker)
    Encaminhamento dos acertos respostas sem erro com nota < 0,75 (custo: checagem desnecessária)
    AUROC                      probabilidade de uma resposta com erro ter nota menor que uma sem erro
    Defesa combinada           respostas com erro encaminhadas e barradas pelo FactChecker, pelos vereditos da
                               rodada do FactChecker de 13/11/2026 (sem nova chamada)

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\ConfidenceScorer\\eval_confidence_scorer.py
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
GOLD = ROOT / "data" / "evaluation" / "FactCheckerAgent" / "gold_standard_fact_checker.json"
FC_RUN = ROOT / "data" / "evaluation" / "FactCheckerAgent" / "output" / "fact_checker_results_20261113_230934.csv"
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUTPUT_DIR = BASE / "output"
THRESHOLD = 0.75


def auroc(bad, good):
    """P(nota de erro < nota de acerto), empates contam meio."""
    pairs = len(bad) * len(good)
    return sum((b < g) + 0.5 * (b == g) for b in bad for g in good) / pairs if pairs else None


def main():
    parser = argparse.ArgumentParser(description="Avalia o ConfidenceScorerAgent.")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from config import MODEL_NAME_LITE
    agent = AGENT_TOOLS["confidence_scorer"]
    plans = {q["id"]: q["reasoning_plan"] for q in json.load(open(RANKER, encoding="utf-8"))}
    fc = {r["id"]: r["barrada"] == "True" for r in csv.DictReader(open(FC_RUN, encoding="utf-8-sig"))}
    gold = json.load(open(GOLD, encoding="utf-8"))[:args.limit]
    rows = []
    for g in gold:
        t0 = time.time()
        out = agent.execute_task(question=g["question"], analysis=g["analysis"], query=g["query"], results=g["results"],
                                 reasoning_plan=plans.get(g["origem"], {}), params=g["params"])
        latency = (time.time() - t0) * 1000
        score = float(out.get("score", 0.5))
        routed = score < THRESHOLD
        rows.append({"id": g["id"], "classe": g["classe"], "com_erro": g["deve_barrar"], "nota": round(score, 3),
                     "encaminhada": routed, "barrada_fc_13_11": fc.get(g["id"]),
                     "fallback": "modo de segurança" in str(out.get("justificativa", "")),
                     "latencia_ms": round(latency, 1), "justificativa": str(out.get("justificativa", ""))[:300]})
        print(f"{g['id']:<44} nota {score:.2f} {'-> FactChecker' if routed else ''}", flush=True)

    bad = [r for r in rows if r["com_erro"]]
    good = [r for r in rows if not r["com_erro"]]
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["classe"]].append(r)
    caught = [r for r in bad if r["encaminhada"] and r["barrada_fc_13_11"]]
    lat = sorted(r["latencia_ms"] for r in rows)
    mean = lambda rs: round(sum(r["nota"] for r in rs) / len(rs), 3) if rs else None
    metrics = {
        "modelo": MODEL_NAME_LITE, "limiar": THRESHOLD, "total": len(rows), "com_erro": len(bad), "sem_erro": len(good),
        "Encaminhamento_dos_erros": f"{sum(r['encaminhada'] for r in bad)}/{len(bad)}",
        "Encaminhamento_dos_acertos": f"{sum(r['encaminhada'] for r in good)}/{len(good)}",
        "AUROC": round(auroc([r["nota"] for r in bad], [r["nota"] for r in good]), 4) if bad and good else None,
        "Nota_media": {"com_erro": mean(bad), "sem_erro": mean(good)},
        "Por_classe": {k: {"n": len(v), "encaminhadas": sum(r["encaminhada"] for r in v), "nota_media": mean(v)}
                       for k, v in sorted(by_class.items())},
        "Defesa_combinada_erros_barrados": f"{len(caught)}/{len(bad)}",
        "Fallbacks": sum(r["fallback"] for r in rows),
        "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"confidence_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"confidence_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
