"""
Monta o gabarito do SemanticPlannerAgent a partir dos 100 planos do gabarito do QueryPlanRanker.

Cada item do gabarito do ranqueador traz a pergunta, o plano lógico de referência (goal, primary_entity, filters,
group_by_dimensions) e a consulta Cypher que o realiza, revisados em 13/11/2026 e executados contra o banco. O gabarito
do planejador reaproveita esses planos, com três normalizações:
    tempo      o nó Dia só tem a propriedade 'data'; ano, mês e dia da semana viram data.year, data.month e
               data.dayOfWeek (Dia.ano e Dia.data.year são a mesma restrição), com os valores dos parâmetros
               da consulta ([6, 7] para 'final de semana', [1..5] para 'dias úteis');
    existência um filtro que só exige a relação (Sinistro.dano_ambiental 'existe', que a consulta escreve como
               (s)-[:CAUSOU_DANO]->(:DanoAmbiental)) vira filtro de existência sobre a entidade da relação;
    entidade   a entidade principal é a unidade que a consulta conta ou soma, como manda o prompt do planejador
               (o gabarito do ranqueador usava a dimensão agrupada, Municipio em '5 municípios com mais acidentes');
    objetivo   'volume total' passa a SUM, objetivo que o prompt define para somas de propriedade numérica;
    rótulos    os rótulos da consulta formam o subesquema de referência que o planejador recebe na avaliação
               (vinculação de esquema perfeita), para isolar o planejador dos erros do SchemaLinkingAgent.
Cada filtro restante é conferido no Neo4j: a entidade e a propriedade existem e algum nó tem aquele valor. Item com
filtro que não passa aborta a montagem.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\5-SemanticPlanner\\build_gold_semantic_planner.py
"""
import contextlib
import io
import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUT = BASE / "input" / "gold_standard_semantic_planner.json"
TIME = {"ano": "data.year", "data.year": "data.year", "year": "data.year",
        "mes": "data.month", "data.month": "data.month", "month": "data.month",
        "dia_semana": "data.dayOfWeek", "dayofweek": "data.dayOfWeek", "data.dayofweek": "data.dayOfWeek"}
EXISTS = {"QPR-010": ("Sinistro", "dano_ambiental", "DanoAmbiental")}
# O plano descreve o recorte em prosa ('liquido ou derramamento') e a consulta exige só a relação.
EXISTS_ONLY = {("QPR-053", "DanoAmbiental")}
# Objetivo pela taxonomia do prompt do planejador: 'volume total' é soma de propriedade numérica (SUM).
GOAL_FIX = {"QPR-021": "SUM"}
# 'Média de pessoas por acidente': a média é por sinistro, embora a consulta conte pessoas.
UNIT_FIX = {"QPR-003": "Sinistro"}
# O plano resume uma lista da consulta numa palavra ('severo' = com vítimas feridas ou fatais).
LIST_FROM_PARAMS = {("QPR-017", "Sinistro", "classificacao_acidente")}


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def canonical_dim(entity, prop):
    return f"Dia.{TIME.get(prop.lower(), prop)}" if entity == "Dia" else f"{entity}.{prop}"


def counted_unit(cypher):
    """Unidade que a consulta conta ou soma: o rótulo da variável em count()/sum()/avg()."""
    aliases = {a: l for a, l in re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", cypher)}
    ret = cypher[cypher.upper().rfind("RETURN"):]
    for text in (ret, cypher):
        m = re.search(r"\bcount\s*\(\s*(?:DISTINCT\s+)?(\w+)\s*\)", text, re.I) or re.search(r"\b(?:sum|avg)\s*\(\s*(\w+)\.", text, re.I)
        if m and m.group(1) in aliases:
            return aliases[m.group(1)]
    return None


def time_value(plan_term, params):
    """Valor temporal pelos parâmetros da consulta: lista de inteiros ('final_semana' -> [6, 7])."""
    lists = [v for v in params.values() if isinstance(v, list) and all(isinstance(x, int) for x in v)]
    if lists:
        return sorted(lists[0])
    nums = [int(n) for n in re.findall(r"\d+", str(plan_term))]
    if re.fullmatch(r"\s*\d+\s*-\s*\d+\s*", str(plan_term)):
        return list(range(nums[0], nums[1] + 1))
    return nums if len(nums) > 1 else nums[0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        from config import neo4j_driver, NEO4J_DATABASE
        from utils import generate_full_schema
    schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    props = {n["label"]: {p["name"] for p in n.get("properties", [])} for n in schema["nodes"]}

    items, problems = [], []
    for q in json.load(open(RANKER, encoding="utf-8")):
        plan = q["reasoning_plan"]
        filters = []
        for f in plan.get("filters", []):
            e, p, v = f["target_entity"], f["target_property"], f["detected_term"]
            if q["id"] in EXISTS and (e, p) == EXISTS[q["id"]][:2]:
                filters.append({"entity": EXISTS[q["id"]][2], "property": "*", "value": "existe", "exists": True})
                continue
            if e == "Dia":
                filters.append({"entity": "Dia", "property": TIME.get(p.lower(), p), "value": time_value(v, q["params"])})
                continue
            if str(v).lower() in ("qualquer", "existe") or (q["id"], e) in EXISTS_ONLY:
                filters.append({"entity": e, "property": "*", "value": "existe", "exists": True})
                continue
            cmp = re.match(r"^\s*(?:idade\s*)?([<>]=?)\s*(\d+)\s*$", str(v))
            if cmp:  # comparação numérica ('idade <= 12', '>10000'): vale a entidade, a propriedade e o limite
                filters.append({"entity": e, "property": p, "op": cmp.group(1), "value": int(cmp.group(2)),
                                "property_aliases": ["idade"] if p == "data_nascimento" else []})
                continue
            if isinstance(v, str) and " ou " in v or (q["id"], e, p) in LIST_FROM_PARAMS:
                lists = [x for x in q["params"].values() if isinstance(x, list) and all(isinstance(y, str) for y in x)]
                v = lists[0] if lists else v
            if e not in props or p not in props[e]:
                problems.append((q["id"], f"{e}.{p} não existe"))
                continue
            with neo4j_driver.session(database=NEO4J_DATABASE) as s:
                if isinstance(v, list):  # lista (IN): cada valor tem de existir
                    found = s.run(f"UNWIND $v AS x OPTIONAL MATCH (n:`{e}`) WHERE toLower(toString(n.`{p}`)) = "
                                  f"toLower(toString(x)) WITH x, count(n) AS c RETURN min(c) > 0 AS ok", v=v).single()["ok"]
                elif isinstance(v, bool):
                    found = s.run(f"MATCH (n:`{e}`) WHERE n.`{p}` = $v RETURN count(n) > 0 AS ok", v=v).single()["ok"]
                else:  # o banco grava sem acento ('palhoca'); tenta o valor como está e sem acento
                    found = any(s.run(f"MATCH (n:`{e}`) WHERE toLower(toString(n.`{p}`)) = toLower(toString($v)) "
                                      f"RETURN count(n) > 0 AS ok", v=x).single()["ok"] for x in {str(v), fold(str(v))})
            if not found:
                problems.append((q["id"], f"{e}.{p} = {v!r} não encontrado"))
            filters.append({"entity": e, "property": p, "value": v})
        group_by = [canonical_dim(*g.split(".", 1)) for g in plan.get("group_by_dimensions", [])]
        for g in group_by:
            e, _, p = g.partition(".")
            if e != "Dia" and (e not in props or p not in props[e]):
                problems.append((q["id"], f"agrupamento {g} não existe"))
        labels = sorted(set(re.findall(r"\(\s*\w*\s*:\s*`?(\w+)`?", q["gold_query"])))
        # Entidade principal pela regra do prompt do planejador: a unidade contada ('5 municípios com mais acidentes'
        # conta Sinistro). O gabarito do ranqueador usava a dimensão agrupada (Municipio) em 29 planos.
        unit = UNIT_FIX.get(q["id"]) or counted_unit(q["gold_query"]) or plan["primary_entity"]
        items.append({"id": q["id"], "question": q["question"], "goal": GOAL_FIX.get(q["id"], plan["goal"]), "primary_entity": unit,
                      "filters": filters, "group_by": group_by, "schema_labels": labels, "gold_query": q["gold_query"]})
    if problems:
        raise SystemExit(f"Planos com elementos fora do banco: {problems}")
    OUT.parent.mkdir(exist_ok=True)
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} planos, {sum(len(i['filters']) for i in items)} filtros, "
          f"{sum(len(i['group_by']) for i in items)} agrupamentos -> {OUT}")


if __name__ == "__main__":
    main()
