"""
Avaliação do SemanticPlannerAgent (seção 8.5): objetivo, entidade principal, filtros (entidade, propriedade, valor),
agrupamentos, plano exato e Reasoning Quality.

A pergunta passa pelo semantic_planner_node do workflow: exemplos dinâmicos (k=2), o agente registrado em AGENT_TOOLS,
a sanitização contra o esquema, o replanejamento quando um valor citado fica sem filtro e a conferência dos termos do
plano. O planejador recebe o subesquema de referência (os rótulos da consulta do gabarito e as relações entre eles),
para que um erro do SchemaLinkingAgent, avaliado à parte na seção 8.4, não conte contra ele.

Gabarito (build_gold_semantic_planner.py): os 100 planos do gabarito do QueryPlanRanker, com os valores conferidos no
banco. Comparação, sem LLM:
    objetivo            goal igual ao do gabarito
    entidade principal  primary_entity igual
    filtro              mesma entidade, mesma propriedade (Dia.ano = Dia.data.year) e mesmo valor, sem acento e sem
                        diferença de caixa; listas comparadas como conjuntos ('10, 11, 12' = [10, 11, 12], '1-5' =
                        [1..5]); comparação numérica pelo limite; filtro de existência por qualquer filtro na entidade
    filtro (sem valor)  só entidade e propriedade, para separar erro de mapeamento de erro de valor
    agrupamento         'Entidade.propriedade' igual, com o tempo normalizado
    plano exato         objetivo, entidade, todos os filtros e todos os agrupamentos certos, nada a mais
    Reasoning Quality   0,4 objetivo + 0,4 entidade + 0,2 F1 de filtros e agrupamentos (definição da seção 8.5)
Planning Length (filtros + agrupamentos do plano) é descritivo: mais componentes não quer dizer plano melhor.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_SemanticPlanner.py
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\scripts\\eval_SemanticPlanner.py --ids QPR-001 QPR-017
"""
import argparse
import contextlib
import copy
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
BASE = ROOT / "data" / "evaluation" / "5-SemanticPlanner"
GOLD = BASE / "input" / "gold_standard_semantic_planner.json"
OUTPUT_DIR = BASE / "output"
TIME = {"ano": "data.year", "data.year": "data.year", "year": "data.year", "mes": "data.month", "data.month": "data.month",
        "month": "data.month", "dia_semana": "data.dayOfWeek", "dayofweek": "data.dayOfWeek",
        "data.dayofweek": "data.dayOfWeek"}


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", str(text).lower()) if unicodedata.category(c) != "Mn").strip()


def prop_of(entity, prop):
    return TIME.get(fold(prop), prop) if entity == "Dia" else prop


def dim(text):
    e, _, p = str(text).partition(".")
    return f"{e}.{prop_of(e, p)}"


def values(v):
    """Valor como conjunto normalizado: listas, '10, 11, 12', 'a ou b', '1-5'."""
    if isinstance(v, bool):
        return {str(v).lower()}
    if isinstance(v, (int, float)):
        return {str(int(v)) if float(v).is_integer() else str(v)}
    if isinstance(v, list):
        return set().union(*(values(x) for x in v)) if v else set()
    t = fold(v)
    if t in MONTHS:
        return {MONTHS[t]}
    if re.fullmatch(r"(fim|final|finais|fins)[ _]de[ _]semana|final_semana|sabado e domingo", t):
        return {"6", "7"}  # Dia.data.dayOfWeek: 6 = sábado, 7 = domingo
    if re.fullmatch(r"dias? ute?is|dia_util", t):
        return {"1", "2", "3", "4", "5"}
    rng = re.fullmatch(r"(\d+)\s*-\s*(\d+)", t)
    if rng:
        return {str(i) for i in range(int(rng.group(1)), int(rng.group(2)) + 1)}
    parts = [p.strip() for p in re.split(r",|;|\s+ou\s+", t) if p.strip()]
    split_e = [q.strip() for p in parts for q in re.split(r"\s+e\s+", p)]
    if len(split_e) > len(parts) and all(q in MONTHS or q.isdigit() for q in split_e):  # 'outubro, novembro e dezembro'
        parts = split_e
    parts = [MONTHS.get(p, p) for p in parts]
    return set(parts) if len(parts) > 1 else {parts[0]} if parts else {t}


MONTHS = {m: str(i) for i, m in enumerate(["janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto",
                                            "setembro", "outubro", "novembro", "dezembro"], 1)}


def dia_property(prop, value):
    """Dia.data com '2023' é o ano; com 'finais de semana', o dia da semana; com 'março', o mês."""
    prop = prop_of("Dia", prop)
    if prop != "data":
        return prop
    vals = values(value)
    if vals and all(re.fullmatch(r"(19|20)\d\d", v) for v in vals):
        return "data.year"
    if vals and vals <= set("1234567") and re.search(r"seman|util|uteis|sabado|domingo", fold(value)):
        return "data.dayOfWeek"
    if vals and all(v in MONTHS.values() for v in vals) and re.search("|".join(MONTHS), fold(value)):
        return "data.month"
    return prop


def merge_same_property(filters):
    """Vários filtros na mesma propriedade são uma lista IN ('chuva' + 'neblina' = IN ['chuva', 'neblina'])."""
    merged = {}
    for f in filters:
        key = (f["entity"], f["property"])
        if key in merged:
            prev = merged[key]["value"]
            merged[key]["value"] = (prev if isinstance(prev, list) else [prev]) + (f["value"] if isinstance(f["value"], list) else [f["value"]])
        else:
            merged[key] = dict(f)
    return list(merged.values())


def pred_filters(plan):
    out = []
    for f in plan.get("filters") or []:
        e, p, v = f.get("target_entity", ""), f.get("target_property", ""), f.get("detected_term")
        out.append({"entity": e, "property": dia_property(p, v) if e == "Dia" else p, "value": v})
    out = merge_same_property(out)
    if plan.get("time_frame") and not any(f["entity"] == "Dia" for f in out):  # ano dito só no time_frame
        out.append({"entity": "Dia", "property": "data.year", "value": plan["time_frame"]})
    return out


def matches(g, p, with_value=True):
    if g.get("exists"):
        return p["entity"] == g["entity"] or fold(g["entity"]) in fold(p["property"]).replace("_", "")
    props = {g["property"], *g.get("property_aliases", [])}
    if p["entity"] != g["entity"] or p["property"] not in props:
        return False
    if not with_value:
        return True
    if "op" in g:
        return str(g["value"]) in re.findall(r"\d+", str(p["value"]))
    return values(p["value"]) == values(g["value"])


def pair(gold, pred, with_value=True):
    used, hit = set(), 0
    for g in gold:
        for i, p in enumerate(pred):
            if i not in used and matches(g, p, with_value):
                used.add(i)
                hit += 1
                break
    return hit


def prf(tp, n_gold, n_pred):
    r = tp / n_gold if n_gold else 1.0
    p = tp / n_pred if n_pred else (1.0 if not n_gold else 0.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    parser = argparse.ArgumentParser(description="Avalia o SemanticPlannerAgent pelo nó do workflow.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    parser.add_argument("--rescore", help="CSV salvo: reaproveita os planos e recalcula as métricas com o gabarito atual.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        import workflow
        from config import neo4j_driver, NEO4J_DATABASE, MODEL_NAME_FULL
        from utils import generate_full_schema
    full_schema = generate_full_schema(neo4j_driver, NEO4J_DATABASE)
    planner = workflow.AGENT_TOOLS["planner"]
    calls = []
    real_execute = planner.execute_task

    def recording_execute(*a, **k):  # grava cada plano bruto (o primeiro e o do replanejamento)
        calls.append(real_execute(*a, **k))
        return calls[-1]

    planner.execute_task = recording_execute

    gold = json.load(open(GOLD, encoding="utf-8"))
    saved = {r["id"]: r for r in csv.DictReader(open(args.rescore, encoding="utf-8-sig"))} if args.rescore else {}
    if args.ids:
        gold = [g for g in gold if g["id"] in args.ids]
    rows = []
    for g in gold:
        sub = workflow._expand_schema(full_schema, {"nodes": [], "relationships": []}, set(g["schema_labels"]))
        state = {"question": g["question"], "schema_str_for_prompt": workflow.summarize_schema_for_prompt(sub),
                 "filtered_schema_json": copy.deepcopy(sub), "live_schema": full_schema, "is_processing_sub_queries": False}
        if g["id"] in saved:  # planos da rodada salva, métricas pelo gabarito atual
            old = saved[g["id"]]
            plan = {"goal": old["goal"], "primary_entity": old["entidade"]}
            pf = merge_same_property(json.loads(old["plano_filtros"]))
            pg = [x for x in old["plano_agrup"].split("; ") if x]
            calls[:] = [None] * int(old["chamadas_planner"])
            latency = float(old["latencia_ms"])
        else:
            calls.clear()
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                plan = workflow.semantic_planner_node(state).get("reasoning_plan") or {}
            latency = (time.time() - t0) * 1000
            pf = pred_filters(plan)
            pg = [dim(d) for d in plan.get("group_by_dimensions") or []]
        gg = list(g["group_by"])
        f_tp, f_tp_np = pair(g["filters"], pf), pair(g["filters"], pf, with_value=False)
        g_tp = len(set(gg) & set(pg))
        goal_ok = plan.get("goal") == g["goal"]
        ent_ok = plan.get("primary_entity") == g["primary_entity"]
        _, _, cond_f1 = prf(f_tp + g_tp, len(g["filters"]) + len(gg), len(pf) + len(set(pg)))
        exact = goal_ok and ent_ok and f_tp == len(g["filters"]) == len(pf) and set(gg) == set(pg)
        rows.append({"id": g["id"], "goal_gold": g["goal"], "goal": plan.get("goal"), "goal_ok": goal_ok,
                     "entidade_gold": g["primary_entity"], "entidade": plan.get("primary_entity"), "entidade_ok": ent_ok,
                     "filtros_gold": len(g["filters"]), "filtros_plano": len(pf), "filtros_certos": f_tp,
                     "filtros_certos_sem_valor": f_tp_np, "agrup_gold": len(gg), "agrup_plano": len(set(pg)), "agrup_certos": g_tp,
                     "exato": exact, "rq": round(0.4 * goal_ok + 0.4 * ent_ok + 0.2 * cond_f1, 4),
                     "planning_length": len(pf) + len(pg), "chamadas_planner": len(calls), "latencia_ms": round(latency, 1),
                     "gabarito_filtros": json.dumps(g["filters"], ensure_ascii=False),
                     "plano_filtros": json.dumps(pf, ensure_ascii=False, default=str),
                     "gabarito_agrup": "; ".join(gg), "plano_agrup": "; ".join(pg), "pergunta": g["question"]})
        r = rows[-1]
        print(f"{g['id']} goal {'ok' if goal_ok else r['goal']:<12} ent {'ok' if ent_ok else r['entidade']:<18} "
              f"filtros {f_tp}/{len(g['filters'])} (+{len(pf) - f_tp}) agrup {g_tp}/{len(gg)}{'  EXATO' if exact else ''}", flush=True)

    n = len(rows)
    fp, fr, ff = prf(sum(r["filtros_certos"] for r in rows), sum(r["filtros_gold"] for r in rows), sum(r["filtros_plano"] for r in rows))
    np_, nr, nf = prf(sum(r["filtros_certos_sem_valor"] for r in rows), sum(r["filtros_gold"] for r in rows), sum(r["filtros_plano"] for r in rows))
    gp, gr, gf = prf(sum(r["agrup_certos"] for r in rows), sum(r["agrup_gold"] for r in rows), sum(r["agrup_plano"] for r in rows))
    lat = sorted(r["latencia_ms"] for r in rows)
    pct = lambda x: round(100 * x, 2)
    metrics = {
        "modelo": MODEL_NAME_FULL, "total": n,
        "Objetivo": pct(sum(r["goal_ok"] for r in rows) / n), "Entidade_principal": pct(sum(r["entidade_ok"] for r in rows) / n),
        "Filtros": {"precisao": pct(fp), "recall": pct(fr), "F1": pct(ff)},
        "Filtros_sem_valor": {"precisao": pct(np_), "recall": pct(nr), "F1": pct(nf)},
        "Agrupamentos": {"precisao": pct(gp), "recall": pct(gr), "F1": pct(gf)},
        "Plano_exato": pct(sum(r["exato"] for r in rows) / n),
        "Reasoning_Quality": pct(sum(r["rq"] for r in rows) / n),
        "Planning_Length_medio": round(sum(r["planning_length"] for r in rows) / n, 2),
        "Planning_Length_gabarito": round(sum(r["filtros_gold"] + r["agrup_gold"] for r in rows) / n, 2),
        "Replanejamentos": sum(r["chamadas_planner"] > 1 for r in rows),
        "Latencia_media_ms": round(sum(lat) / n, 1), "Latencia_p95_ms": lat[int(0.95 * (n - 1))],
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"planner_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"planner_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
