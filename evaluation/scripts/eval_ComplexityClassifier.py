"""
Avaliação do QueryComplexityClassifierAgent (seção 8.6): Acurácia, Macro-F1, Matriz de Confusão, caminho rápido
e latência.

A pergunta passa pelo complexity_classification_node do workflow, que chama o agente registrado em AGENT_TOOLS
(juiz de outra família, llm_judge, com o mini de reserva) e aplica a regra que desfaz a decomposição de proporções
numa fonte só. A rota (regex ou LLM) é lida dos contadores do próprio agente.

Dois conjuntos, reportados à parte:
    desenvolvimento   complexidade_teste.csv, as 100 perguntas em que a regex e o prompt foram calibrados
                      (sem parâmetros extraídos: params vazio);
    separado          complexidade_heldout_pipeline.csv, as 100 perguntas da avaliação de ponta a ponta, rotuladas
                      pelos critérios do prompt a partir da consulta Cypher do gabarito (coluna 'regra'), com os
                      parâmetros do gabarito. Nenhuma delas foi usada para ajustar o agente.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_ComplexityClassifier.py
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_ComplexityClassifier.py --conjunto separado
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
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "evaluation" / "7-ComplexityClassifier"
SETS = {"desenvolvimento": BASE / "input" / "complexidade_teste.csv",
        "separado": BASE / "input" / "complexidade_heldout_pipeline.csv"}
OUTPUT_DIR = BASE / "output"
LABELS = ["SIMPLE", "MODERATE", "COMPLEX"]


def summarize(rows):
    pairs = [(r["gold"], r["pred"]) for r in rows]
    f1s = []
    for c in LABELS:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        if tp + fn:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    fast = [r for r in rows if r["rota"] == "regex"]
    slow = [r for r in rows if r["rota"] == "llm"]
    lat = lambda rs: {"n": len(rs), "media_ms": round(sum(r["latencia_ms"] for r in rs) / len(rs), 1) if rs else None,
                      "max_ms": max((r["latencia_ms"] for r in rs), default=None),
                      "acuracia": round(100 * sum(r["acerto"] for r in rs) / len(rs), 2) if rs else None}
    return {"total": len(rows), "suporte": {c: sum(g == c for g, _ in pairs) for c in LABELS},
            "Acuracia": round(100 * sum(g == p for g, p in pairs) / len(pairs), 2),
            "Macro_F1": round(sum(f1s) / len(f1s), 4),
            "Matriz": {g: {p: sum(1 for a, b in pairs if a == g and b == p) for p in LABELS} for g in LABELS},
            "Caminho_rapido_regex": lat(fast), "Caminho_LLM": lat(slow),
            "Latencia_media_ms": round(sum(r["latencia_ms"] for r in rows) / len(rows), 1),
            "Tempo_total_s": round(sum(r["latencia_ms"] for r in rows) / 1000, 2),
            "Erros": [{k: r[k] for k in ("qid", "gold", "pred", "rota", "pergunta")} for r in rows if not r["acerto"]]}


def main():
    parser = argparse.ArgumentParser(description="Avalia o QueryComplexityClassifierAgent.")
    parser.add_argument("--conjunto", choices=["desenvolvimento", "separado", "ambos"], default="ambos")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens de cada conjunto.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
        from config import JUDGE_MODEL_NAME
    agent = workflow.AGENT_TOOLS["complexity_classifier"]

    names = ["desenvolvimento", "separado"] if args.conjunto == "ambos" else [args.conjunto]
    rows = []
    for name in names:
        for g in list(csv.DictReader(open(SETS[name], encoding="utf-8-sig")))[:args.limit]:
            params = json.loads(g.get("params") or "{}")
            llm_before = agent.metrics["llm_calls"]
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                out = workflow.complexity_classification_node({"question": g["query"], "params": params})
            latency = (time.time() - t0) * 1000
            cls = out.get("complexity_classification") or {}
            pred = str(cls.get("complexity", "")).upper()
            gold = g["expected_complexity"].strip().upper()
            rows.append({"conjunto": name, "qid": g["QID"], "gold": gold, "pred": pred, "acerto": pred == gold,
                         "rota": "llm" if agent.metrics["llm_calls"] > llm_before else "regex",
                         "decompoe": bool(cls.get("requires_decomposition")),
                         "fallback": "fallback_error" in (cls.get("detected_patterns") or []),
                         "latencia_ms": round(latency, 1), "regra_gabarito": g.get("regra", ""),
                         "pergunta": g["query"], "justificativa": str(cls.get("reasoning", ""))[:200]})
            r = rows[-1]
            print(f"{name[:3]} {r['qid']:<5} {gold:<9} -> {pred:<9} {r['rota']:<5}{'' if r['acerto'] else '  <-- ERRO'}", flush=True)

    metrics = {"modelo": JUDGE_MODEL_NAME, "Fallbacks": sum(r["fallback"] for r in rows)}
    for name in names:
        metrics[name] = summarize([r for r in rows if r["conjunto"] == name])
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"complexity_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"complexity_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
