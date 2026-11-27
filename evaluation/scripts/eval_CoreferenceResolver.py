"""
Avaliação do CoreferenceResolutionAgent (seção 8.2): roteamento (Acurácia, Macro-F1) e fidelidade da reescrita.

Chama execute_task, o caminho que o coreference_resolution_node usa: sem histórico a pergunta passa direto; com
histórico, o classificador decide se ela depende do contexto; se depender, o agente reescreve, confere a reescrita
(_rewrite_problem), tenta de novo uma vez e, se continuar inválida, devolve a pergunta original. O histórico é uma
ConversationSession com o turno anterior e os parâmetros acumulados, resumida por get_history_summary.

Roteamento: a decisão do classificador é gravada a cada chamada (sem histórico conta como INDEPENDENTE, a mesma
regra do agente). Reescrita: para os itens que dependem do contexto, o juiz de outra família (llm_judge) recebe o
histórico, a pergunta original e a pergunta que o fluxo entregou ao próximo agente, e diz quais conceitos esperados
estão presentes e se a reescrita inventou condição que não está na pergunta nem no histórico. Os termos proibidos
(o filtro que a pergunta trocou, como 'Joinville' em 'E em Itajaí?') são conferidos por palavra inteira, sem LLM.

    Cobertura            fração média dos conceitos esperados presentes na pergunta entregue
    Reescrita perfeita   todos os conceitos, nada inventado e nenhum termo proibido

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_CoreferenceResolver.py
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
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "evaluation" / "2-Coreference"
GOLD = BASE / "input" / "coreference_gold_standard.csv"
OUTPUT_DIR = BASE / "output"

JUDGE_PROMPT = (
    "Você avalia a reescrita de uma pergunta feita a um sistema de dados de sinistros de trânsito. A reescrita deve "
    "tornar a pergunta autônoma, trazendo do histórico o que ela deixa implícito.\n\n"
    "HISTÓRICO: {history}\nPARÂMETROS DO TURNO ANTERIOR: {params}\nPERGUNTA ORIGINAL: {question}\n"
    "PERGUNTA ENTREGUE AO SISTEMA: {rewrite}\n\nCONCEITOS ESPERADOS: {keywords}\n\n"
    "Para cada conceito esperado, diga se ele está presente na pergunta entregue, escrito igual ou com sentido "
    "equivalente (sinônimo, plural, valor resolvido, como 'ano anterior' -> '2022'). Diga também se a pergunta "
    "entregue acrescenta alguma condição (filtro, local, período, tipo) que não está na pergunta original nem no "
    "histórico.\n"
    "Responda só com JSON: {{\"presentes\": [<conceitos presentes>], \"ausentes\": [<conceitos ausentes>], "
    "\"inventou\": <true|false>, \"justificativa\": \"até 25 palavras\"}}"
)


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", str(text).lower()) if unicodedata.category(c) != "Mn")


def has_word(text, term):
    return re.search(rf"(?<!\w){re.escape(fold(term))}(?!\w)", fold(text)) is not None


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


def macro_f1(pairs):
    f1s = []
    for c in (True, False):
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        if tp + fn:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def main():
    parser = argparse.ArgumentParser(description="Avalia o CoreferenceResolutionAgent.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from assets import ConversationSession
        from config import MODEL_NAME_LITE, JUDGE_MODEL_NAME, llm_judge
    agent = AGENT_TOOLS["coreference_resolver"]
    seen = {}
    real_classify = agent._classify_dependency

    def recording_classify(question, history_summary):  # grava a decisão do classificador
        seen["dependente"] = real_classify(question, history_summary)
        return seen["dependente"]

    agent._classify_dependency = recording_classify

    gold = list(csv.DictReader(open(GOLD, encoding="utf-8-sig"), delimiter=";"))
    if args.ids:
        gold = [g for g in gold if g["id"] in args.ids]
    rows = []
    for g in gold:
        history = "" if g["history_summary"].strip().lower() == "vazio" else g["history_summary"].strip()
        params = json.loads(g["accumulated_params"] or "{}")
        session = ConversationSession(f"eval_coref_{g['id']}")
        if history:
            session.add_turn(question=history, params=params, final_answer=history)
        expected = g["expected_context_flag"].strip().lower() == "true"
        seen.clear()
        t0 = time.time()
        delivered = agent.execute_task(g["current_question"], session)
        latency = (time.time() - t0) * 1000
        predicted = bool(seen.get("dependente", False))
        row = {"id": g["id"], "esperado_dependente": expected, "previsto_dependente": predicted,
               "acerto_roteamento": expected == predicted, "reescreveu": delivered != g["current_question"],
               "pergunta": g["current_question"], "entregue": delivered, "latencia_ms": round(latency, 1),
               "cobertura": "", "inventou": "", "proibidos_presentes": "", "perfeita": "", "ausentes": "",
               "justificativa": "", "nota": g.get("nota", "")}
        if expected:
            keywords = json.loads(g["expected_keywords"] or "[]")
            forbidden = [t for t in json.loads(g.get("forbidden_keywords") or "[]") if has_word(delivered, t)]
            verdict = parse_json(llm_judge.invoke(JUDGE_PROMPT.format(
                history=history or "(vazio)", params=json.dumps(params, ensure_ascii=False), question=g["current_question"],
                rewrite=delivered, keywords=json.dumps(keywords, ensure_ascii=False))).content) if keywords else {"presentes": []}
            said = {fold(x).strip() for x in (verdict.get("presentes") or [])}
            present = [k for k in keywords if fold(k).strip() in said]
            coverage = len(present) / len(keywords) if keywords else 1.0
            invented = bool(verdict.get("inventou"))
            row.update({"cobertura": round(coverage, 3), "inventou": invented, "proibidos_presentes": "; ".join(forbidden),
                        "perfeita": coverage == 1.0 and not invented and not forbidden,
                        "ausentes": "; ".join(k for k in keywords if k not in present),
                        "justificativa": str(verdict.get("justificativa", ""))[:200]})
        rows.append(row)
        line = f"{g['id']:>4} {'DEP' if expected else 'IND'} -> {'DEP' if predicted else 'IND'}"
        line += "" if row["acerto_roteamento"] else "  <-- ERRO"
        if expected:
            line += f"  cobertura {row['cobertura']}" + ("" if row["perfeita"] else "  <-- REESCRITA")
        print(line, flush=True)

    pairs = [(r["esperado_dependente"], r["previsto_dependente"]) for r in rows]
    dep = [r for r in rows if r["esperado_dependente"]]
    metrics = {
        "modelo_agente": MODEL_NAME_LITE, "juiz": JUDGE_MODEL_NAME, "total": len(rows),
        "dependentes": len(dep), "independentes": len(rows) - len(dep),
        "Acuracia_roteamento": round(100 * sum(r["acerto_roteamento"] for r in rows) / len(rows), 2),
        "Macro_F1_roteamento": round(macro_f1(pairs), 4),
        "Matriz": {"IND->IND": sum(1 for g, p in pairs if not g and not p), "IND->DEP": sum(1 for g, p in pairs if not g and p),
                   "DEP->IND": sum(1 for g, p in pairs if g and not p), "DEP->DEP": sum(1 for g, p in pairs if g and p)},
        "Cobertura_media": round(100 * sum(r["cobertura"] for r in dep) / len(dep), 2) if dep else None,
        "Reescritas_perfeitas": f"{sum(bool(r['perfeita']) for r in dep)}/{len(dep)}",
        "Reescritas_com_invencao": sum(bool(r["inventou"]) for r in dep),
        "Reescritas_com_termo_proibido": sum(bool(r["proibidos_presentes"]) for r in dep),
        "Dependentes_entregues_sem_reescrita": sum(not r["reescreveu"] for r in dep),
        "Latencia_media_ms": round(sum(r["latencia_ms"] for r in rows) / len(rows), 1),
        "Erros_roteamento": [{k: r[k] for k in ("id", "esperado_dependente", "pergunta", "nota")} for r in rows if not r["acerto_roteamento"]],
        "Reescritas_imperfeitas": [{k: r[k] for k in ("id", "pergunta", "entregue", "ausentes", "inventou", "proibidos_presentes")}
                                   for r in dep if not r["perfeita"]],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"coreference_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"coreference_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
