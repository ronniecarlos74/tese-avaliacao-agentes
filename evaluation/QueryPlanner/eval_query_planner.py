"""
Avaliação do planejador estrutural de consultas (query_planning_node) nas subconsultas de volume.

Na execução de ponta a ponta de 14/11/2026, três perguntas multi-fato (Q92, Q95 e Q97) perderam a subconsulta de
volume: o CypherLint a barrou nas três tentativas e a resposta trouxe só a série de sinistros. Na bancada do
GenerativeQueryAgent, que recebe o plano de referência, a mesma subconsulta sai certa; a falha está no que o fluxo
entrega ao gerador. Esta avaliação refaz esse trecho do fluxo com os nós reais:

    schema_linking_node (pergunta-raiz) -> query_planning_node (subpergunta, plano lógico e parâmetros gravados no
    trace da execução) -> query_generation_node -> cypher_lint_node, com até três tentativas, a mensagem da guarda
    voltando ao gerador como no fluxo -> execução no Neo4j.

Casos: as subconsultas de volume das três regressões e, como controle, as de três perguntas que acertaram (Q91, Q94
e Q99). Q97 usa o texto que a decomposição passa a produzir (a dimensão "por município" restituída) e o plano lógico
refeito pelo SemanticPlanner real a partir dele.

    Conexo       os padrões de MATCH do plano estrutural formam um só componente (sem produto cartesiano)
    Plano válido o plano passa pela validação de esquema e de parâmetros do nó
    Lint ok      a consulta final passa pelo CypherLint em até três tentativas
    Volume ok    os volumes não nulos da consulta coincidem com os da coluna de volume do gabarito da pergunta-raiz
                 (multiconjunto, arredondado), o que confere o recorte da subconsulta

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\QueryPlanner\\eval_query_planner.py
"""
import ast
import contextlib
import csv
import io
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
TRACE = ROOT / "data" / "evaluation" / "Pipeline" / "terminal_trace_20261114_184601.log"
GOLD = ROOT / "data" / "evaluation" / "Pipeline" / "gold_standard_complete.json"
CASES = [  # (pergunta, subconsulta de volume, tipo, texto da subpergunta quando a decomposição o altera, rótulos tirados)
    ("Q92", 1, "regressao", None),
    # No fluxo, o SchemaLinker selecionou 6 dos 7 rótulos do gabarito de Q92 (Recall de esquema de 85,7%), sem o Sensor
    # que liga a leitura ao local; o caso reproduz esse recorte para exercitar a ligação dos padrões desligados.
    ("Q92", 1, "regressao", None, ["Sensor"]),
    ("Q95", 1, "regressao", None),
    ("Q97", 1, "regressao", "Em 2023, qual é o tráfego total acima de 120 km/h, considerando apenas as faixas de "
                            "velocidade '121-140', '141-160' e '160', por município?"),
    ("Q91", 1, "controle", None),
    ("Q94", 1, "controle", None),
    ("Q99", 1, "controle", None),
]


def trace_case(qid, sub):
    """Pergunta-raiz, subpergunta, plano lógico e parâmetros que o planejador estrutural recebeu no fluxo."""
    lines, inside = [], False
    for line in open(TRACE, encoding="utf-8", errors="ignore"):
        if re.search(r"⏳ \[Q\d+\] Avaliando", line):
            if inside:
                break
            inside = f"[{qid}]" in line
        if inside:
            lines.append(line)
    root = re.search(r"Avaliando: '(.*)'", lines[0]).group(1)
    start = next(i for i, l in enumerate(lines) if f"Executando Sub-Query [{sub}]:" in l)
    question = re.search(r"Executando Sub-Query \[\d+\]: (.*) ---", lines[start]).group(1)
    block = lines[start:]
    plan = next(ast.literal_eval(l.split("gerado com sucesso: ", 1)[1].strip())
                for l in block if "Plano lógico desacoplado gerado com sucesso" in l)
    params = next(json.loads(l.split(" params=", 1)[1]) for l in block if "[QueryPlanner] Inicio." in l)
    return root, question, plan, params


def connected(patterns):
    comps = []
    for p in patterns:
        names = set(re.findall(r"\(\s*([A-Za-z_]\w*)", str(p)))
        joined = [c for c in comps if c & names]
        comps = [c for c in comps if not (c & names)] + [names.union(*joined)]
    return len(comps) <= 1


def volumes(rows, column=None):
    out = []
    for row in rows or []:
        values = [row[column]] if column else [v for v in row.values()]
        out.append([round(float(v)) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow as wf
        from config import neo4j_driver, NEO4J_DATABASE, MODEL_NAME_FULL as MODEL_NAME
        from utils import execute_cypher_query, generate_full_schema
    live_schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    gold = {(g["id"] if isinstance(g["id"], str) else "Q%02d" % g["id"]): g for g in json.load(open(GOLD, encoding="utf-8"))}
    rows = []
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="Só estes casos (ex.: Q92.1-sem-Sensor).")
    args = parser.parse_args()
    for qid, sub, kind, override, *rest in CASES:
        drop = rest[0] if rest else []
        case_id = f"{qid}.{sub}" + (f"-sem-{'-'.join(drop)}" if drop else "")
        if args.ids and case_id not in args.ids:
            continue
        t0 = time.time()
        root, question, plan, params = trace_case(qid, sub)
        state = {"question": root, "live_schema": live_schema, "params": dict(params)}
        with contextlib.redirect_stdout(io.StringIO()):
            state.update(wf.schema_linking_node(state) or {})
            if drop:
                linked = state["filtered_schema_json"]
                linked = {**linked, "nodes": [n for n in linked["nodes"] if n.get("label") not in drop],
                          "relationships": [r for r in linked.get("relationships", [])
                                            if r.get("start") not in drop and r.get("end") not in drop]}
                state["filtered_schema_json"] = linked
                state["schema_str_for_prompt"] = wf.summarize_schema_for_prompt(linked)
            state.update({"question": override or question, "is_processing_sub_queries": True, "original_question": root,
                          "decomposition_plan": {"root_question": root}, "reasoning_plan": plan, "attempts": 0,
                          "complexity_classification": {"complexity": "MODERATE"}, "error": None})
            if override:
                state["reasoning_plan"] = wf.semantic_planner_node(state).get("reasoning_plan") or plan
            planned = wf.query_planning_node(state)
        state.update(planned)
        qplan = planned.get("query_plan") or {}
        plan_ok = not planned.get("error")
        lint_ok, error, query, last = False, "", "", ""
        for attempt in range(3):
            with contextlib.redirect_stdout(io.StringIO()):
                state.update(wf.query_generation_node(state))
                linted = wf.cypher_lint_node(state)
            state.update(linted)
            query = state.get("query") or ""
            if not linted.get("error"):
                lint_ok = True
                break
            last = linted["error"]
            state["attempts"] = attempt + 1
        result = execute_cypher_query(neo4j_driver, query, state["params"]) if lint_ok else {"response": []}
        gen = [v for r in volumes(result.get("response")) for v in r if v]
        g = gold[qid]
        gold_rows = execute_cypher_query(neo4j_driver, g["cypher"], g.get("gold_params") or {}).get("response", [])
        column = list(gold_rows[0].keys())[1] if gold_rows else None
        ref = [v for r in volumes(gold_rows, column) for v in r if v]
        volume_ok = bool(ref) and (Counter(ref) - Counter(gen)) == Counter()
        rows.append({"id": case_id, "tipo": kind, "subpergunta": state["question"],
                     "conexo": connected(qplan.get("match_patterns") or []), "plano_valido": plan_ok,
                     "lint_ok": lint_ok, "tentativas": state["attempts"] + (1 if lint_ok else 0),
                     "volume_ok": volume_ok, "volumes_gabarito": len(ref), "volumes_gerados": len(gen),
                     "padroes": json.dumps(qplan.get("match_patterns"), ensure_ascii=False),
                     "consulta": query, "ultima_reprovacao": last[:300], "latencia_s": round(time.time() - t0, 1)})
        r = rows[-1]
        print(f"{r['id']:<7} {kind:<9} conexo={r['conexo']!s:<5} plano={plan_ok!s:<5} lint={lint_ok!s:<5} "
              f"volume={volume_ok!s:<5} ({len(gen)} de {len(ref)})", flush=True)
    metrics = {"modelo": MODEL_NAME, "total": len(rows)}
    for kind in ("regressao", "controle"):
        part = [r for r in rows if r["tipo"] == kind]
        metrics[kind] = {k: f"{sum(r[k] for r in part)}/{len(part)}" for k in ("conexo", "plano_valido", "lint_ok", "volume_ok")}
    out = BASE / "output"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(out / f"query_planner_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(out / f"query_planner_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
