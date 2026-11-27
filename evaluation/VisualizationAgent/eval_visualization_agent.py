"""
Avaliação do VisualizationAgent (Quadro 31: Task Completion, adequação do gráfico, fidelidade aos dados, passos e latência).

O agente recebe a pergunta e um DataFrame e escreve código Plotly, que roda num REPL com até 3 tentativas
(Reflexion). A verificação é determinística, sem LLM juiz: o script executa de novo o código aceito sobre os mesmos
dados, recupera a figura e confere

    Task Completion     o agente devolveu um HTML válido (pass@3);
    Tipo de gráfico     os traços da figura correspondem ao tipo pedido no gabarito (barra, pizza, linha, mapa...),
                        inclusive modificadores (horizontal, empilhado, agrupado, rosca, escala log, eixo invertido);
    Fidelidade          todas as colunas obrigatórias do gabarito aparecem na figura (pelos valores ou pelo nome),
                        e nenhuma coluna inexistente foi usada (uma coluna inventada derruba a execução);
    Passos              tentativas até o sucesso; Latência por item.

Distribuição real (--reais): as perguntas do gabarito do QueryPlanRanker que pedem gráfico, com o resultado real
da consulta de referência no Neo4j; o tipo esperado vem do objetivo do plano (TREND: linha ou barra por período;
DISTRIBUTION e RANKING: barra ou pizza).

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\VisualizationAgent\\eval_visualization_agent.py
    venv\\Scripts\\python.exe data\\evaluation\\VisualizationAgent\\eval_visualization_agent.py --limit 5
    venv\\Scripts\\python.exe data\\evaluation\\VisualizationAgent\\eval_visualization_agent.py --reais
"""
import argparse
import base64
import contextlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
GOLD = BASE / "gold_standard_visualization_agent.json"
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUTPUT_DIR = BASE / "output"
REAL_IDS = ["QPR-051", "QPR-076", "QPR-085", "QPR-092", "QPR-100"]
GOAL_TYPES = {"TREND": {"scatter", "bar"}, "DISTRIBUTION": {"bar", "pie", "treemap"}, "RANKING": {"bar"}}

# Tipo pedido no gabarito -> traços Plotly aceitos.
TYPE_RULES = [
    (r"cascata|waterfall", {"waterfall"}), (r"indicador|gauge", {"indicator"}), (r"radar|polar", {"scatterpolar", "barpolar"}),
    (r"parallel", {"parcats", "parcoords"}), (r"densidade \(px\.density_mapbox|mapa de densidade", {"densitymapbox", "densitymap"}),
    (r"mapa", {"scattermapbox", "scattermap", "scattergeo"}), (r"treemap", {"treemap"}), (r"sunburst", {"sunburst"}),
    (r"heatmap", {"histogram2d", "heatmap"}), (r"histograma", {"histogram"}), (r"box plot", {"box"}), (r"violin", {"violin"}),
    (r"bolhas|scatter|dispers", {"scatter"}), (r"área", {"scatter"}), (r"barras ou linhas", {"bar", "scatter"}),
    (r"linha", {"scatter"}), (r"pizza|rosca|donut|pie", {"pie"}), (r"barra|coluna|bar", {"bar"}),
]


def expected_types(text):
    t = text.lower()
    for pattern, types in TYPE_RULES:
        if re.search(pattern, t):
            return types
    return set()


def is_straight_line(tr):
    try:
        x, y = np.asarray(tr.x, dtype=float), np.asarray(tr.y, dtype=float)
    except (TypeError, ValueError):
        return False
    if len(x) < 2 or len(set(x.tolist())) < 2:
        return False
    slope, intercept = np.polyfit(x, y, 1)
    return bool(np.allclose(y, slope * x + intercept, rtol=1e-6, atol=1e-6))


def modifiers_ok(text, fig, question=""):
    """Modificadores pedidos no gabarito (horizontal, empilhado, rosca...) e linha de tendência pedida na pergunta."""
    t, traces, layout = text.lower(), list(fig.data), fig.layout
    checks = []
    if re.search(r"tend[eê]ncia|trendline", question.lower()) and any(tr.type == "scatter" for tr in traces):
        checks.append(any(is_straight_line(tr) for tr in traces if "lines" in str(getattr(tr, "mode", "") or "")))
    if "horizonta" in t:
        checks.append(any(getattr(tr, "orientation", None) == "h" for tr in traces))
    if "empilhad" in t and "área" not in t:
        checks.append(layout.barmode in ("stack", "relative"))
    if "agrupad" in t:
        checks.append(layout.barmode == "group")
    if ("rosca" in t or "donut" in t) and "pizza" not in t:  # "Pizza ou Rosca" aceita as duas
        checks.append(any((getattr(tr, "hole", 0) or 0) > 0 for tr in traces))
    if "logar" in t:
        checks.append("log" in (layout.yaxis.type, layout.xaxis.type))
    if "invertido" in t:
        checks.append("reversed" in (layout.yaxis.autorange, layout.xaxis.autorange))
    if "bolhas" in t:
        checks.append(any(getattr(getattr(tr, "marker", None), "size", None) is not None for tr in traces))
    if "área" in t:
        checks.append(any(getattr(tr, "stackgroup", None) or getattr(tr, "fill", None) for tr in traces))
    if "linha" in t and "barras ou linhas" not in t:
        checks.append(any("lines" in str(getattr(tr, "mode", "") or "") for tr in traces if tr.type == "scatter"))
    if "múltipla" in t:
        checks.append(sum(tr.type == "scatter" for tr in traces) >= 2)
    return all(checks)


def figure_text(fig):
    """Valores e rótulos da figura como texto (arrays numpy, títulos, hovertemplates)."""
    def walk(obj, out):
        if isinstance(obj, dict) and "bdata" in obj and "dtype" in obj:  # Plotly 6 guarda arrays numéricos em base64
            values = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=np.dtype(obj["dtype"])).tolist()
            walk(values, out)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v, out)
        elif isinstance(obj, (list, tuple, np.ndarray)):
            for v in list(obj)[:2000]:
                walk(v, out)
        elif obj is not None:
            out.append(str(obj))
    out = []
    walk(fig.to_dict(), out)
    return out


def plotted_points(fig):
    for tr in fig.data:
        for key in ("x", "labels", "values", "y", "z", "lat", "r"):
            v = getattr(tr, key, None)
            if v is not None:
                yield len(v)
                break


def columns_used(fig, df, columns, code=""):
    tokens = figure_text(fig)
    points = max(plotted_points(fig), default=0)
    joined = " ".join(tokens).lower()
    as_set = {t.strip().lower() for t in tokens}
    missing = []
    for col in columns:
        if col not in df.columns:
            continue
        if re.search(rf"\b{re.escape(col.lower())}\b", joined):
            continue  # o nome aparece no hover, no eixo ou na legenda
        values = {str(v).strip().lower() for v in df[col].dropna().tolist()}
        numeric = {str(float(v)) for v in df[col].dropna().tolist() if isinstance(v, (int, float))}
        if values and (values <= as_set or (numeric and numeric <= {str(float(x)) for x in as_set if re.fullmatch(r"-?\d+(\.\d+)?", x)})):
            continue
        # Coluna derivada (ex.: número do mês convertido em nome): o código a usa e o gráfico mostra todos os seus valores.
        if re.search(rf"['\"]{re.escape(col)}['\"]", code) and points >= df[col].nunique():
            continue
        missing.append(col)
    return missing


def rebuild_figure(code, df):
    """Executa de novo o código aceito (já validado pela checagem de segurança do agente) sobre os mesmos dados."""
    import plotly.graph_objects as go
    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    df.to_csv(csv_path, index=False)
    html = csv_path.replace(".csv", ".html")
    # Função de substituição: o caminho do Windows tem barras que o re.sub leria como escape.
    code = re.sub(r"read_csv\(\s*r?(['\"]).*?\1", lambda m: f"read_csv({csv_path!r}", code)
    code = re.sub(r"write_html\(\s*r?(['\"]).*?\1", lambda m: f"write_html({html!r}", code)
    ns = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, ns)
        figs = [v for v in ns.values() if isinstance(v, go.Figure)]
        return ns.get("fig") if isinstance(ns.get("fig"), go.Figure) else (figs[-1] if figs else None)
    finally:
        for p in (csv_path, html):
            if os.path.exists(p):
                os.remove(p)


def run_item(agent, question, df):
    out_html = str(OUTPUT_DIR / "tmp_plot.html")
    t0 = time.time()
    result = agent.execute_task(question, df, output_filename=out_html)
    latency = time.time() - t0
    if os.path.exists(out_html):
        os.remove(out_html)
    fig, rebuild_error = None, ""
    if result.get("status") == "success":
        try:
            fig = rebuild_figure(result.get("code_used", ""), df)
        except Exception as exc:
            rebuild_error = str(exc)[:200]
    return result, fig, latency, rebuild_error


def summarize(rows):
    n = len(rows)
    ok = [r for r in rows if r["sucesso"]]
    lat = sorted(r["latencia_s"] for r in rows)
    return {"n": n, "Task_Completion": round(100 * len(ok) / n, 2),
            "Tipo_correto": round(100 * sum(r["tipo_ok"] for r in rows) / n, 2),
            "Tipo_e_modificadores": round(100 * sum(r["tipo_ok"] and r["modificadores_ok"] for r in rows) / n, 2),
            "Colunas_completas": round(100 * sum(r["sucesso"] and not r["colunas_ausentes"] for r in rows) / n, 2),
            "Passos_medios": round(sum(r["tentativas"] for r in ok) / len(ok), 2) if ok else None,
            "Na_primeira_tentativa": sum(r["tentativas"] == 1 for r in ok),
            "Latencia_media_s": round(sum(lat) / n, 2), "Latencia_p95_s": lat[int(0.95 * (n - 1))]}


def main():
    parser = argparse.ArgumentParser(description="Avalia o VisualizationAgent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--reais", action="store_true", help="Perguntas reais que pedem gráfico, com dados do Neo4j.")
    parser.add_argument("--rescore", help="CSV salvo: reaproveita o código gerado e refaz só as verificações (sem LLM).")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    OUTPUT_DIR.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import VisualizationAgent
        from config import neo4j_driver
        from utils import execute_cypher_query
    agent = VisualizationAgent("EvalVisualizer")

    if args.reais:
        ranker = {x["id"]: x for x in json.load(open(RANKER, encoding="utf-8"))}
        cases = []
        for rid in REAL_IDS:
            x = ranker[rid]
            data = execute_cypher_query(neo4j_driver, x["gold_query"], x["params"]).get("response") or []
            cases.append({"id": rid, "question": x["question"], "input_data": data,
                          "types": GOAL_TYPES.get(x["reasoning_plan"]["goal"], set()), "spec": x["reasoning_plan"]["goal"],
                          "columns": list(data[0].keys()) if data else []})
    else:
        gold = json.load(open(GOLD, encoding="utf-8"))
        if args.ids:
            gold = [x for x in gold if x["id"] in args.ids]
        if args.limit:
            gold = gold[:args.limit]
        cases = [{"id": x["id"], "question": x["question"], "input_data": x["input_data"],
                  "types": expected_types(x["expected_metrics"]["expected_chart_type"]),
                  "spec": x["expected_metrics"]["expected_chart_type"], "columns": x["expected_metrics"]["mandatory_columns"]}
                 for x in gold]

    saved = {}
    if args.rescore:
        saved = {r["id"]: r for r in pd.read_csv(args.rescore, keep_default_na=False).to_dict("records")}
    rows = []
    for c in cases:
        df = pd.DataFrame(c["input_data"])
        if c["id"] in saved:
            old = saved[c["id"]]
            ok = str(old["sucesso"]) == "True" or bool(old["codigo"]) and str(old["erro"]) == ""
            result = {"status": "success" if old["codigo"] and int(old["tentativas"] or 0) > 0 else "error",
                      "attempts": int(old["tentativas"] or 0), "code_used": old["codigo"], "error": old["erro"]}
            latency, fig, rebuild_error = float(old["latencia_s"]), None, ""
            if result["status"] == "success":
                try:
                    fig = rebuild_figure(old["codigo"], df)
                except Exception as exc:
                    rebuild_error = str(exc)[:200]
        else:
            result, fig, latency, rebuild_error = run_item(agent, c["question"], df)
        success = result.get("status") == "success" and fig is not None
        traces = sorted({tr.type for tr in fig.data}) if fig is not None else []
        type_ok = success and bool(set(traces) & c["types"])
        mods_ok = success and (modifiers_ok(c["spec"], fig, c["question"]) if not args.reais else True)
        missing = columns_used(fig, df, c["columns"], result.get("code_used") or "") if success else c["columns"]
        rows.append({"id": c["id"], "esperado": c["spec"], "tracos": ", ".join(traces), "sucesso": success,
                     "tentativas": result.get("attempts", 0), "tipo_ok": type_ok, "modificadores_ok": mods_ok,
                     "colunas_ausentes": ", ".join(missing), "latencia_s": round(latency, 2),
                     "erro": (result.get("error") or rebuild_error or "")[:300], "codigo": result.get("code_used", "")})
        flag = "" if success and type_ok and mods_ok and not missing else "  <-- " + (
            "falhou" if not success else "tipo" if not type_ok else "modificador" if not mods_ok else f"colunas {missing}")
        print(f"[{c['id']}] {traces} tent={result.get('attempts', 0)} {latency:.1f}s{flag}", flush=True)

    metrics = {"Geral": summarize(rows),
               "Falhas": [{k: r[k] for k in ("id", "esperado", "tracos", "colunas_ausentes", "erro")} for r in rows
                          if not (r["sucesso"] and r["tipo_ok"] and r["modificadores_ok"] and not r["colunas_ausentes"])]}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "visualization_reais" if args.reais else "visualization"
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{prefix}_results_{stamp}.csv", index=False, encoding="utf-8-sig")
    json.dump(metrics, open(OUTPUT_DIR / f"{prefix}_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
