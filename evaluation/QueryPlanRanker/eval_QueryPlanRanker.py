"""
Avaliação do QueryPlanRankerAgent (Quadro 31: Single-Shot EX, Ranker EX, ΔEX, MRR e NDCG@3),
acrescida do teto do oráculo e da diversidade entre candidatas.

Estudo de ablação: cada item traz a pergunta, o plano e os parâmetros, que vão ao agente real com o
resumo do esquema completo e três exemplos recuperados no FAISS, como no fluxo (as mesmas entradas da
avaliação do GenerativeQueryAgent). O agente gera três candidatas com o modelo cheio nas temperaturas
0,0, 0,4 e 0,8, executa cada uma e vota no resultado mais frequente.

Definições:
    Acerto (EX)      Critério do Spider 2.0: o resultado tem o mesmo número de linhas do gabarito e cada coluna
                     do gabarito aparece entre as colunas do resultado, comparadas como listas ordenadas de
                     valores (textos sem caixa e acentos, números arredondados a 2 casas), sem depender do nome
                     ou da ordem. Colunas a mais não reprovam: o gabarito traz só o que a pergunta pede (rótulos
                     e o valor), e a consulta pode trazer junto, por exemplo, a contagem que deu o percentual.
                     Consulta que falha conta como erro.
    Single-Shot EX   Acerto da candidata de temperatura 0,0, a que o gerador simples produziria.
    Ranker EX        Acerto da consulta escolhida pela votação.
    ΔEX              Ranker EX menos Single-Shot EX, em pontos percentuais.
    Oráculo@3        Ao menos uma das três candidatas acerta: o teto que a votação pode alcançar.
    MRR, NDCG@3      Sobre a ordem final do agente (grupos por votos e, no grupo, por temperatura), com
                     relevância binária. Candidatas que falham ou que o agente descarta ficam fora da lista;
                     item sem candidata certa vale 0.
    Diversidade      Número de resultados distintos entre as candidatas que executaram.

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\QueryPlanRanker\\eval_QueryPlanRanker.py
    venv\\Scripts\\python.exe data\\evaluation\\QueryPlanRanker\\eval_QueryPlanRanker.py --limit 3
    venv\\Scripts\\python.exe data\\evaluation\\QueryPlanRanker\\eval_QueryPlanRanker.py --rescore output\\arquivo.csv
"""
import argparse
import csv
import json
import logging
import math
import os
import sys
import threading
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
GOLD_FILE = BASE / "gold_standard_query_ranker.json"
OUTPUT_DIR = BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"
EXAMPLES_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_examples.json"
TEMPERATURES = (0.0, 0.4, 0.8)


def norm_value(value):
    if isinstance(value, bool) or value is None:
        return str(value).lower()
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, (list, tuple)):
        return tuple(sorted(str(norm_value(v)) for v in value))
    text = unicodedata.normalize("NFKD", str(value).strip().lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def norm_columns(rows):
    """Resultado como multiconjunto de colunas: cada coluna vira a lista ordenada dos seus valores normalizados."""
    rows = [r if isinstance(r, dict) else {"valor": r} for r in rows or []]
    keys = list(rows[0]) if rows else []
    columns = Counter(tuple(sorted(f"{type(v).__name__}:{v}" for v in (norm_value(r.get(k)) for r in rows))) for k in keys)
    return len(rows), columns


def same_answer(gen, gold):
    """Critério do Spider 2.0 (Lei et al., 2025): mesmo número de linhas e cada coluna do gabarito presente no
    resultado gerado, sem depender de nome ou ordem. Colunas a mais (uma contagem ao lado do percentual) não reprovam."""
    n_gen, cols_gen = gen
    n_gold, cols_gold = gold
    return n_gen == n_gold and not (cols_gold - cols_gen)


def ndcg(relevances, k=3):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(relevances[:k]))
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(relevances, reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def main():
    parser = argparse.ArgumentParser(description="Avalia o QueryPlanRankerAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--ids", nargs="*", help="Avalia só estes itens.")
    parser.add_argument("--rescore", help="Reexecuta no banco as candidatas de um CSV salvo e compara com o gabarito atual, "
                                          "sem chamar o modelo (a escolha e a ordem do agente são mantidas).")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    from agents import AGENT_TOOLS, GenerativeQueryAgent
    from assets import DynamicExampleProvider
    from config import embeddings_model, neo4j_driver
    from utils import execute_cypher_query, summarize_schema_for_prompt

    schema = json.load(open(SCHEMA_FILE, encoding="utf-8"))
    schema_snippets = summarize_schema_for_prompt(schema)
    gold = json.load(open(GOLD_FILE, encoding="utf-8"))
    if args.ids:
        gold = [x for x in gold if x["id"] in set(args.ids)]
    if args.limit:
        gold = gold[:args.limit]

    saved = {}
    if args.rescore:
        with open(args.rescore, encoding="utf-8-sig") as f:
            saved = {r["id"]: r for r in csv.DictReader(f)}
        gold = [x for x in gold if x["id"] in saved]
    else:
        ranker = AGENT_TOOLS["query_plan_ranker"]
        examples = DynamicExampleProvider(str(EXAMPLES_FILE), embeddings_model)

    cache = {}

    def run(query, params):
        """Multiconjunto normalizado do resultado, ou None se a consulta falha."""
        if not query:
            return None
        key = (query, json.dumps(params, sort_keys=True, ensure_ascii=False, default=str))
        if key not in cache:
            result = execute_cypher_query(neo4j_driver, query, params)
            cache[key] = None if result.get("error") else norm_columns(result.get("response") or [])
        return cache[key]

    rows = []
    for item in gold:
        params = item["params"]
        if args.rescore:
            r = saved[item["id"]]
            by_temp = {t: r[f"consulta_t{t}"] for t in TEMPERATURES}
            winner, ranking, failure = r["consulta_escolhida"], json.loads(r["ordem_do_agente"] or "[]"), r["falha"]
        else:
            by_temp, lock, failure = {}, threading.Lock(), ""
            original = GenerativeQueryAgent.execute_task

            def spy(agent_self, *a, **kw):
                out = original(agent_self, *a, **kw)
                with lock:
                    by_temp[float(agent_self.name.rsplit("-", 1)[1])] = (out or {}).get("query", "")
                return out

            result = None
            try:
                with patch.object(GenerativeQueryAgent, "execute_task", autospec=True, side_effect=spy):
                    result = ranker.execute_task(reasoning_plan=item["reasoning_plan"], params=params,
                                                 schema_snippets=schema_snippets,
                                                 examples=examples.get_relevant_examples(item["question"], k=3),
                                                 question=item["question"], schema_json=schema)
            except Exception as exc:
                failure = str(exc)
            winner = (result or {}).get("query", "")
            ranking = (result or {}).get("ranking", [])
            if not result and not failure:
                failure = "nenhuma candidata válida"

        gold_rows = run(item["gold_query"], params)
        if gold_rows is None:
            logging.error("Gabarito %s falhou na execução.", item["id"])

        def hit(query):
            got = run(query, params)
            return int(got is not None and gold_rows is not None and same_answer(got, gold_rows))

        hits = {t: hit(by_temp.get(t, "")) for t in TEMPERATURES}
        executed = [run(by_temp.get(t, ""), params) for t in TEMPERATURES]
        distinct = len({(e[0], tuple(sorted(e[1].elements()))) for e in executed if e is not None})
        relevances = [hit(q) for q in ranking]
        mrr = next((1 / (i + 1) for i, rel in enumerate(relevances) if rel), 0.0)
        rows.append({
            "id": item["id"], "pergunta": item["question"], "objetivo": item["reasoning_plan"].get("goal"),
            "single_shot": hits[0.0], "ranker": hit(winner), "oraculo": int(any(hits.values())),
            "acertos_t0.0": hits[0.0], "acertos_t0.4": hits[0.4], "acertos_t0.8": hits[0.8],
            "candidatas_executadas": sum(e is not None for e in executed), "resultados_distintos": distinct,
            "MRR": round(mrr, 4), "NDCG3": round(ndcg(relevances), 4),
            "consulta_escolhida": winner, "ordem_do_agente": json.dumps(ranking, ensure_ascii=False),
            **{f"consulta_t{t}": by_temp.get(t, "") for t in TEMPERATURES}, "falha": failure,
        })
        last = rows[-1]
        print(f"[{item['id']}] single={last['single_shot']} ranker={last['ranker']} oráculo={last['oraculo']} "
              f"distintos={distinct} MRR={mrr:.2f}")

    n = len(rows)

    def pct(key, rs=rows):
        return round(100 * sum(r[key] for r in rs) / len(rs), 2) if rs else None

    divergent = [r for r in rows if r["resultados_distintos"] > 1]
    metrics = {
        "n": n,
        "Single_Shot_EX": pct("single_shot"), "Ranker_EX": pct("ranker"),
        "Delta_EX_pp": round(pct("ranker") - pct("single_shot"), 2),
        "Oraculo_at_3": pct("oraculo"),
        "MRR": round(sum(r["MRR"] for r in rows) / n, 4), "NDCG_at_3": round(sum(r["NDCG3"] for r in rows) / n, 4),
        "Itens_com_resultados_iguais": sum(r["resultados_distintos"] == 1 for r in rows),
        "Itens_com_resultados_divergentes": len(divergent),
        "Divergentes_single_shot_EX": pct("single_shot", divergent), "Divergentes_ranker_EX": pct("ranker", divergent),
        "Ranker_corrigiu": sum(r["ranker"] and not r["single_shot"] for r in rows),
        "Ranker_piorou": sum(r["single_shot"] and not r["ranker"] for r in rows),
        "EX_por_temperatura": {str(t): pct(f"acertos_t{t}") for t in TEMPERATURES},
        "Falhas": sum(bool(r["falha"]) for r in rows),
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"ranker_results_{stamp}.csv"
    metrics_path = OUTPUT_DIR / f"ranker_metrics_{stamp}.json"
    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(metrics_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nResultados: {results_path}\nMétricas:   {metrics_path}")


if __name__ == "__main__":
    main()
