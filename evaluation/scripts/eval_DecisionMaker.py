"""
Avaliação do DecisionLLMAgent (roteador mestre, seção 8.1): Acurácia, Macro-F1 e Matriz de Confusão.

Chama o agente real (AGENT_TOOLS["decision_maker"], com o prompt e o modelo em uso) e monta o histórico como o
master_decision_node o recebe: uma ConversationSession com os turnos anteriores, resumida por get_history_summary
(sem histórico, "Nenhum histórico disponível."). Um turno anterior que devolveu dados leva a marca de registros
disponíveis, a mesma que o agente vê no fluxo.

Rotas: db, history, local_compute, general, visualization, none. Uma rota fora do contrato vira db, como no nó.
A coluna 'aceitas' do gabarito traz um rótulo alternativo para itens que a definição das rotas admite ler de duas
formas; a métrica principal é estrita, e a leitura alternativa é reportada à parte.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_DecisionMaker.py
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_DecisionMaker.py --ids Q101 Q109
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
BASE = ROOT / "data" / "evaluation" / "1-DecisonMaker"
GOLD = BASE / "input" / "questions.csv"
OUTPUT_DIR = BASE / "output"
CLASSES = ["db", "history", "local_compute", "general", "visualization", "none"]


def session_from_mock(mock, session_cls):
    """Converte 'Usuário: ... | Sistema: ...' numa sessão com um turno, como a que o fluxo grava."""
    session = session_cls("eval")
    if not mock.strip():
        return session
    m = re.match(r"\s*Usu[aá]rio:\s*(.*?)\s*\|\s*Sistema:\s*(.*)$", mock, re.S)
    question, answer = (m.group(1), m.group(2)) if m else ("", mock)
    pairs = re.findall(r"[^,:.]+:\s*[\d.,]+", answer)  # 'São José: 50, Palhoça: 40' -> 2 registros
    results = [{"linha": p.strip()} for p in pairs] or ([{"valor": answer}] if re.search(r"\d", answer) else None)
    session.add_turn(question=question, params={}, final_answer=answer, results=results)
    return session


def macro_f1(pairs):
    f1s = []
    for c in CLASSES:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        if tp + fn == 0:
            continue  # classe sem suporte no gabarito não entra na média
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def main():
    parser = argparse.ArgumentParser(description="Avalia o DecisionLLMAgent.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from assets import ConversationSession
        from config import MODEL_NAME_LITE
    agent = AGENT_TOOLS["decision_maker"]

    gold = list(csv.DictReader(open(GOLD, encoding="utf-8-sig")))
    if args.ids:
        gold = [g for g in gold if g["qid"] in args.ids]
    rows = []
    for g in gold:
        history = session_from_mock(g["mock_history"], ConversationSession).get_history_summary(max_turns=3)
        t0 = time.time()
        decision = agent.execute_task(g["question"], history)
        latency = (time.time() - t0) * 1000
        pred = str(decision.get("answer_source", "")).strip().lower()
        pred = pred if pred in CLASSES else "db"  # mesma regra do master_decision_node
        accepted = {g["gold_answer_source"]} | ({g["aceitas"]} if g.get("aceitas") else set())
        rows.append({"qid": g["qid"], "gold": g["gold_answer_source"], "pred": pred,
                     "acerto": pred == g["gold_answer_source"], "acerto_leitura_alternativa": pred in accepted,
                     "fallback": "fallback" in str(decision.get("raciocinio", "")).lower(),
                     "latencia_ms": round(latency, 1), "pergunta": g["question"],
                     "raciocinio": str(decision.get("raciocinio", ""))[:400]})
        print(f"{g['qid']} {g['gold_answer_source']:<14} -> {pred:<14}{'' if rows[-1]['acerto'] else '  <-- ERRO'}", flush=True)

    pairs = [(r["gold"], r["pred"]) for r in rows]
    matrix = {t: {p: sum(1 for g, q in pairs if g == t and q == p) for p in CLASSES} for t in CLASSES}
    lat = sorted(r["latencia_ms"] for r in rows)
    metrics = {
        "modelo": MODEL_NAME_LITE, "total": len(rows),
        "suporte": {c: sum(1 for g, _ in pairs if g == c) for c in CLASSES},
        "Acuracia": round(100 * sum(r["acerto"] for r in rows) / len(rows), 2),
        "Macro_F1": round(macro_f1(pairs), 4),
        "Acuracia_leitura_alternativa": round(100 * sum(r["acerto_leitura_alternativa"] for r in rows) / len(rows), 2),
        "Fallbacks": sum(r["fallback"] for r in rows),
        "Matriz": matrix,
        "Latencia_media_ms": round(sum(lat) / len(lat), 1), "Latencia_p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "Erros": [{k: r[k] for k in ("qid", "gold", "pred", "pergunta", "raciocinio")} for r in rows if not r["acerto"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"decision_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"decision_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
