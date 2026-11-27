"""
Avaliação do LocalComputeEngineAgent: exatidão dos cálculos sobre o resultado da consulta anterior.

No fluxo, a rota local_compute entrega ao agente o último conjunto de linhas que o banco devolveu na sessão; o agente
calcula estatísticas em Pandas, um LLM (o mini) redige a resposta a partir delas e a verificação de atribuição
(ungrounded_numbers) troca o texto pelo resumo calculado quando aparece número sem origem. O nó grava confiança 1,0,
e a resposta não passa pelo FactChecker, por isso a exatidão é medida aqui.

Gabarito (gold_standard_local_compute.json): cinco resultados reais do banco (sinistros por ano, oito municípios com
mais sinistros, condições meteorológicas, volume por tipo de veículo contado e sinistros fatais por ano) e 26 perguntas
de cálculo sobre eles, com a resposta calculada em Python: média, soma, soma parcial, máximo, mínimo, diferença,
contagem condicional, variação percentual, proporção e razão.

Acerto, sem LLM: todo número esperado aparece na resposta (formato brasileiro ou não; inteiros exatos, decimais com
tolerância de arredondamento; variação aceita o valor absoluto, 'queda de 15,69%') e todo termo esperado também.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\LocalComputeEngine\\eval_local_compute.py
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
import time
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
GOLD = BASE / "gold_standard_local_compute.json"
OUTPUT_DIR = BASE / "output"
FALLBACK = "Cálculo direto sobre os dados da consulta anterior"


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", str(text).lower()) if unicodedata.category(c) != "Mn")


def numbers(text):
    """Números do texto: '26.558' e '26558' = 26558; '3.319,75' e '3319.75' = 3319,75; '6,22%' = 6,22."""
    out = []
    for tok in re.findall(r"-?\d[\d.,]*\d|-?\d", text):
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", tok):
            out.append(float(tok.replace(".", "").replace(",", ".")))
        elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", tok):
            out.append(float(tok.replace(",", "")))
        elif "," in tok:
            out.append(float(tok.replace(".", "").replace(",", ".")))
        else:
            try:
                out.append(float(tok))
            except ValueError:
                pass
    return out


def has_number(text, expected, absolute=False):
    found = numbers(text)
    if absolute:
        found = [abs(x) for x in found]
        expected = abs(expected)
    tol = 0 if float(expected).is_integer() and abs(expected) >= 1 and "." not in str(expected).rstrip("0").rstrip(".") \
        else max(0.06, 0.001 * abs(expected))
    return any(abs(x - expected) <= tol for x in found)


def main():
    parser = argparse.ArgumentParser(description="Avalia o LocalComputeEngineAgent.")
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from config import MODEL_NAME_LITE
    agent = AGENT_TOOLS["local_compute_engine"]
    gold = json.load(open(GOLD, encoding="utf-8"))
    items = [g for g in gold["itens"] if not args.ids or g["id"] in args.ids]
    rows = []
    for g in items:
        data = gold["datasets"][g["dataset"]]["rows"]
        t0 = time.time()
        answer = agent.execute_task(question=g["pergunta"], last_dataset=data)
        latency = (time.time() - t0) * 1000
        absolute = g["operacao"] == "variacao"
        nums_ok = all(has_number(answer, n, absolute) for n in g["numeros"])
        terms_ok = all(fold(t) in fold(answer) for t in g["termos"])
        rows.append({"id": g["id"], "dataset": g["dataset"], "operacao": g["operacao"], "acerto": nums_ok and terms_ok,
                     "fallback": answer.startswith(FALLBACK), "esperado": json.dumps(g["numeros"] + g["termos"], ensure_ascii=False),
                     "latencia_ms": round(latency, 1), "pergunta": g["pergunta"], "resposta": answer[:600]})
        print(f"{g['id']} {g['operacao']:<22} {'ok' if rows[-1]['acerto'] else 'ERRO'}{'  (resumo calculado)' if rows[-1]['fallback'] else ''}", flush=True)

    by_op = defaultdict(list)
    for r in rows:
        by_op[r["operacao"]].append(r["acerto"])
    lat = sorted(r["latencia_ms"] for r in rows)
    metrics = {"modelo": MODEL_NAME_LITE, "total": len(rows),
               "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
               "Por_operacao": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_op.items())},
               "Respostas_trocadas_pelo_resumo": sum(r["fallback"] for r in rows),
               "Acerto_sem_troca": f"{sum(r['acerto'] for r in rows if not r['fallback'])}/{sum(not r['fallback'] for r in rows)}",
               "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
               "Erros": [{k: r[k] for k in ("id", "pergunta", "esperado", "resposta")} for r in rows if not r["acerto"]]}
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"local_compute_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"local_compute_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
