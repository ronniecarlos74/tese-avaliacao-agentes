"""
Avaliação do HistoryCheckAgent (seção 8.3): Acurácia, Macro-F1, Falso Aceite e Falsa Rejeição.

Cada item vira uma sessão real (ConversationSession em session_manager) com os turnos do histórico, e a pergunta
passa pelo chat_history_node do workflow, com a intenção 'history' herdada do DecisionMaker, a mesma que leva o
fluxo até esse nó. Assim o agente recebe o histórico no formato de get_history_summary e a decisão final inclui as
regras do nó que vêm depois do LLM (termos novos na pergunta, resposta anterior com erro, histórico vazio).
Medem-se as duas decisões: a do agente (saída do LLM) e a do nó (a que o fluxo segue).

    Falso Aceite     a resposta sai da memória (IN_HISTORY) quando o histórico não a contém
                     (gabarito NEEDS_DB ou GENERAL_CONCEPT); é a alucinação de memória.
    Falsa Rejeição   o fluxo vai ao banco (NEEDS_DB) quando o histórico já tinha a resposta (gabarito IN_HISTORY);
                     custa uma consulta, mas não produz resposta errada.

Gabarito: id;history_summary;question;expected_decision;query_snippet;aceitas;nota. Turnos separados por ' || ',
no formato 'Turno N: Q: ... A: ... [DADOS] k registros'. query_snippet é a consulta do turno, que o resumo exibe.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_HistoryChecker.py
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
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "evaluation" / "3-HistoryChecker"
GOLD = BASE / "input" / "historychecker_gold_standard.csv"
OUTPUT_DIR = BASE / "output"
LABELS = ["IN_HISTORY", "GENERAL_CONCEPT", "NEEDS_DB"]


class ErrorCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record):
        if "[HistoryCheck]" in record.getMessage():
            self.count += 1


def parse_turns(text, snippet):
    turns = []
    for chunk in [c for c in text.split(" || ") if c.strip()]:
        m = re.search(r"Q:\s*(.*?)\s*A:\s*(.*?)\s*(?:\[DADOS\]\s*(\d+)\s*registros)?\s*$", chunk, re.S)
        if m:
            turns.append({"question": m.group(1), "answer": m.group(2), "n": int(m.group(3) or 0)})
    if turns and snippet:
        turns[-1]["query"] = snippet
    return turns


def scores(rows, key):
    pairs = [(r["gold"], r[key]) for r in rows]
    f1s = []
    for c in LABELS:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        if tp + fn:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    not_in = [p for g, p in pairs if g != "IN_HISTORY"]
    in_hist = [p for g, p in pairs if g == "IN_HISTORY"]
    fa, fr = sum(p == "IN_HISTORY" for p in not_in), sum(p == "NEEDS_DB" for p in in_hist)
    return {"Acuracia": round(100 * sum(g == p for g, p in pairs) / len(pairs), 2),
            "Macro_F1": round(sum(f1s) / len(f1s), 4),
            "Falso_Aceite": f"{fa}/{len(not_in)} ({100 * fa / len(not_in):.2f}%)" if not_in else None,
            "Falsa_Rejeicao": f"{fr}/{len(in_hist)} ({100 * fr / len(in_hist):.2f}%)" if in_hist else None,
            "Matriz": {g: {p: sum(1 for a, b in pairs if a == g and b == p) for p in LABELS} for g in LABELS}}


def main():
    parser = argparse.ArgumentParser(description="Avalia o HistoryCheckAgent pelo nó do workflow.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    errors = ErrorCounter()
    logging.getLogger().addHandler(errors)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
        from assets import session_manager
        from config import MODEL_NAME_LITE
    agent = workflow.AGENT_TOOLS["history_checker"]
    raw = {}
    real_execute = agent.execute_task

    def recording_execute(question, history_summary):  # grava a saída do LLM antes das regras do nó
        raw["decision"] = real_execute(question, history_summary)
        raw["history"] = history_summary
        return raw["decision"]

    agent.execute_task = recording_execute

    gold = list(csv.DictReader(open(GOLD, encoding="utf-8-sig"), delimiter=";"))
    if args.ids:
        gold = [g for g in gold if g["id"] in args.ids]
    rows = []
    for g in gold:
        sid = f"eval_history_{g['id']}"
        session = session_manager.get_or_create_session(sid)
        session.history.clear()
        for t in parse_turns(g["history_summary"], g.get("query_snippet", "")):
            session.add_turn(question=t["question"], params={}, final_answer=t["answer"], query=t.get("query"),
                             results=[{"registro": i} for i in range(t["n"])] or None)
        raw.clear()
        errors_before = errors.count
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            out = workflow.chat_history_node({"session_id": sid, "question": g["question"],
                                              "master_decision": {"answer_source": "history"}})
        latency = (time.time() - t0) * 1000
        accepted = {g["expected_decision"]} | ({g["aceitas"]} if g.get("aceitas") else set())
        node = out.get("history_decision", "")
        rows.append({"id": g["id"], "gold": g["expected_decision"], "agente": raw.get("decision", ""), "no": node,
                     "acerto_agente": raw.get("decision") == g["expected_decision"],
                     "acerto_no": node == g["expected_decision"], "acerto_no_leitura_alternativa": node in accepted,
                     "regra_do_no": raw.get("decision") != node, "erro_llm": errors.count > errors_before,
                     "latencia_ms": round(latency, 1), "nota": g.get("nota", ""), "pergunta": g["question"]})
        flag = "" if rows[-1]["acerto_no"] else "  <-- ERRO"
        print(f"{g['id']:>4} {g['expected_decision']:<16} agente {rows[-1]['agente']:<16} nó {node:<16}{flag}", flush=True)

    lat = sorted(r["latencia_ms"] for r in rows)
    metrics = {
        "modelo": MODEL_NAME_LITE, "total": len(rows),
        "suporte": {c: sum(r["gold"] == c for r in rows) for c in LABELS},
        "Agente_LLM": scores(rows, "agente"),
        "No_workflow": scores(rows, "no"),
        "No_acuracia_leitura_alternativa": round(100 * sum(r["acerto_no_leitura_alternativa"] for r in rows) / len(rows), 2),
        "Decisoes_alteradas_pelo_no": sum(r["regra_do_no"] for r in rows),
        "Erros_de_chamada_LLM": sum(r["erro_llm"] for r in rows),
        "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "Erros_no": [{k: r[k] for k in ("id", "gold", "agente", "no", "pergunta", "nota")} for r in rows if not r["acerto_no"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"history_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"history_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
