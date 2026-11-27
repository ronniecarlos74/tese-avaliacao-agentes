"""
Avaliação do ErrorClassificationAgent (nó error_diagnoser): o diagnóstico que volta ao gerador de consultas.

Quando uma guarda barra a consulta, o nó error_diagnoser chama o agente com a mensagem da guarda, a consulta, os
parâmetros, o esquema e o plano. O agente classifica a falha por regras (taxonomia com tipo, severidade e estratégia)
e, quando nenhuma regra se aplica, pede ao LLM (o mini) duas dicas de correção. O nó monta o contexto de correção com
o tipo, o problema identificado, a mensagem original da guarda e as dicas, e o devolve ao GenerativeQueryAgent.

Conjunto: mensagens reais das três guardas que alimentam o diagnóstico, tiradas das rodadas salvas das suas avaliações
(13/11/2026), até seis por tipo de defeito: CypherLint (8 tipos, inclusive erros de compilação do Neo4j, que o Lint
repassa), SanityCheck (4 tipos) e QueryValidator (4 tipos, com o marcador [PLAN_MISMATCH]). Cada mensagem vai no
formato em que o workflow a grava no estado.

    Tipo coerente   o tipo atribuído está entre os que descrevem o defeito (ex: contagem sem DISTINCT ->
                    FANOUT_ERROR ou AGGREGATION_LOGIC_ERROR; erro de compilação -> SYNTAX_ERROR)
    Dica coerente   juiz de outra família (llm_judge): as dicas apontam para o problema da mensagem
    Dica desviante  juiz: alguma dica manda corrigir outra coisa que não o problema da mensagem

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\ErrorClassification\\eval_error_classifier.py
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
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
EV = ROOT / "data" / "evaluation"
SOURCES = [
    ("CypherLint", EV / "CypherLint" / "output" / "cypherlint_results_20261113_133308.csv",
     lambda m: "Erro crítico de sintaxe/performance no CypherLint: " + m),
    ("SanityCheck", EV / "SanityCheck" / "output" / "sanity_results_20261113_150455.csv", lambda m: m),
    ("QueryValidator", EV / "QueryValidatorAgent" / "output" / "validator_results_20261113_222445.csv",
     lambda m: f"[PLAN_MISMATCH] {m}"),
]
LINT_GOLD = EV / "CypherLint" / "cypher_lint_gold_standard.json"
LINT_SCHEMA = ROOT / "data" / "dicionario" / "nl2cypher_schema.json"
LLM_TYPE = "SEMANTIC_LOGIC_ERROR"  # tipo atribuído quando as regras não reconhecem e o LLM gera as dicas
EXPECTED = {
    "contagem_sem_distinct": {"FANOUT_ERROR", "AGGREGATION_LOGIC_ERROR", LLM_TYPE},
    "media_com_fan_out": {"FANOUT_ERROR", "AGGREGATION_LOGIC_ERROR", LLM_TYPE},
    "produto_cartesiano": {"TIMEOUT_CARTESIAN", "FANOUT_ERROR", LLM_TYPE},
    "propriedade_inexistente": {"PROPERTY_NOT_EXISTS", LLM_TYPE},
    "propriedade_outro_rotulo": {"PROPERTY_NOT_EXISTS", LLM_TYPE},
    "sintaxe": {"SYNTAX_ERROR"},
    "rotulo_inexistente": {LLM_TYPE},
    "relacao_inexistente": {LLM_TYPE},
    "valor_inexistente": {LLM_TYPE},
    "governanca": {LLM_TYPE},
    "granularidade": {"AGGREGATION_LOGIC_ERROR", LLM_TYPE},
    "filtro_omitido": {"PLAN_MISMATCH_ERROR"}, "valor_trocado": {"PLAN_MISMATCH_ERROR"},
    "entidade_contada": {"PLAN_MISMATCH_ERROR"}, "agregacao_trocada": {"PLAN_MISMATCH_ERROR"},
}
PER_CLASS = 6

JUDGE_PROMPT = (
    "Uma guarda barrou uma consulta Cypher com a MENSAGEM abaixo. Um diagnosticador classificou a falha e escreveu "
    "DICAS de correção para o gerador de consultas.\n\n"
    "MENSAGEM DA GUARDA: {message}\nCONSULTA: {query}\nTIPO ATRIBUÍDO: {etype}\nPROBLEMA IDENTIFICADO: {issue}\n"
    "DICAS: {hints}\n\n"
    "Diga: (1) coerente: as dicas, em conjunto, apontam para o problema que a mensagem descreve; (2) desvia: alguma "
    "dica manda corrigir outra coisa, que a mensagem não aponta e que a consulta não precisa mudar.\n"
    "Responda só com JSON: {{\"coerente\": <true|false>, \"desvia\": <true|false>, \"justificativa\": \"até 25 palavras\"}}"
)


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0)) if m else {}


def full_lint_message(workflow, item, schema):
    """A rodada salva do CypherLint cortou a mensagem em 400 caracteres; o nó do Lint a refaz inteira."""
    state = {"query": item["query"], "params": dict(item["params"]), "question": item["question"],
             "reasoning_plan": item["reasoning_plan"], "live_schema": schema, "attempts": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        return workflow.cypher_lint_node(state).get("error") or ""


def corpus(workflow=None):
    lint_gold = {g["id"]: g for g in json.load(open(LINT_GOLD, encoding="utf-8"))}
    lint_schema = json.load(open(LINT_SCHEMA, encoding="utf-8"))
    items = []
    for source, path, fmt in SOURCES:
        by_class = defaultdict(list)
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            if r["deve_barrar"] == "True" and r["barrada"] == "True" and r["motivo"].strip():
                by_class[r["classe"]].append(r)
        for cls, rs in sorted(by_class.items()):
            for r in sorted(rs, key=lambda x: x["id"])[:PER_CLASS]:
                message = fmt(r["motivo"].strip())
                if source == "CypherLint" and workflow is not None:
                    message = full_lint_message(workflow, lint_gold[r["id"]], lint_schema) or message
                items.append({"id": f"{source}:{r['id']}", "fonte": source, "classe": cls, "mensagem": message,
                              "query": r.get("query", ""), "params": json.loads(r["params"]) if r.get("params") else {}})
    return items


def main():
    parser = argparse.ArgumentParser(description="Avalia o ErrorClassificationAgent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--so-regras", action="store_true", help="Só a classificação por regras, sem LLM nem juiz.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
        from agents import AGENT_TOOLS
        from config import MODEL_NAME_LITE, JUDGE_MODEL_NAME, llm_judge, neo4j_driver, NEO4J_DATABASE
        from utils import generate_full_schema
    agent = AGENT_TOOLS["error_classifier"]
    schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    items = corpus(workflow)[:args.limit]
    rows = []
    for it in items:
        t0 = time.time()
        if args.so_regras:  # mesmas regras, sem a reflexão por LLM
            import agents as agents_module
            real = agents_module.llm

            class NoLLM:
                def with_structured_output(self, *a, **k):
                    raise RuntimeError("sem LLM")

            agents_module.llm = NoLLM()
        try:
            d = agent.execute_task(error_message=it["mensagem"], query=it["query"], params=it["params"], schema=schema, reasoning_plan={})
        finally:
            if args.so_regras:
                agents_module.llm = real
        latency = (time.time() - t0) * 1000
        etype, hints = d.get("type", ""), d.get("hints") or []
        verdict = {} if args.so_regras else parse_json(llm_judge.invoke(JUDGE_PROMPT.format(
            message=it["mensagem"][:1500], query=it["query"][:1500], etype=etype, issue=d.get("specific_issue"),
            hints=json.dumps(hints, ensure_ascii=False)[:1500])).content)
        rows.append({"id": it["id"], "fonte": it["fonte"], "classe": it["classe"], "tipo": etype,
                     "tipo_coerente": etype in EXPECTED[it["classe"]], "por_llm": etype == LLM_TYPE,
                     "dica_coerente": verdict.get("coerente"), "dica_desviante": verdict.get("desvia"),
                     "latencia_ms": round(latency, 1), "mensagem": it["mensagem"][:400],
                     "dicas": " | ".join(str(h) for h in hints)[:600], "justificativa": str(verdict.get("justificativa", ""))[:200]})
        r = rows[-1]
        print(f"{r['id']:<48} {r['classe']:<24} {etype:<24}{'' if r['tipo_coerente'] else '  <-- TIPO'}"
              f"{'  <-- DESVIA' if r['dica_desviante'] else ''}", flush=True)

    by_class = defaultdict(list)
    for r in rows:
        by_class[(r["fonte"], r["classe"])].append(r)
    judged = [r for r in rows if r["dica_coerente"] is not None]
    metrics = {
        "modelo_reflexao": MODEL_NAME_LITE, "juiz": None if args.so_regras else JUDGE_MODEL_NAME, "total": len(rows),
        "Tipo_coerente": f"{sum(r['tipo_coerente'] for r in rows)}/{len(rows)}",
        "Classificados_por_regra": sum(not r["por_llm"] for r in rows),
        "Dica_coerente": f"{sum(bool(r['dica_coerente']) for r in judged)}/{len(judged)}" if judged else None,
        "Dica_desviante": f"{sum(bool(r['dica_desviante']) for r in judged)}/{len(judged)}" if judged else None,
        "Por_classe": {f"{f}:{c}": {"n": len(v), "tipos": sorted({r['tipo'] for r in v}),
                                    "tipo_coerente": sum(r["tipo_coerente"] for r in v),
                                    "desviantes": sum(bool(r["dica_desviante"]) for r in v)} for (f, c), v in sorted(by_class.items())},
        "Latencia_media_ms": round(sum(r["latencia_ms"] for r in rows) / len(rows), 1),
    }
    out = BASE / "output"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_regras" if args.so_regras else "")
    with open(out / f"error_classifier_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(out / f"error_classifier_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
