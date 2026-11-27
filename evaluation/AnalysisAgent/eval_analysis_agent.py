"""
Avaliação do AnalysisAgent (Quadro 31: Answer Faithfulness, Answer Relevance e latência).

Entradas como no fluxo (final_analysis_node): a pergunta, o resultado real da consulta executada no Neo4j e
o recorte da busca (os parâmetros que a consulta usa). As perguntas e consultas vêm do gabarito auditado do
QueryPlanRanker (100) e das cinco consultas certas com resposta zero ou vazia do gabarito do SanityCheck.

Métricas:
    Faithfulness   juiz de outra família (llm_judge): afirmações factuais da resposta sustentadas pelos DADOS
                   e pelo RECORTE, divididas pelo total de afirmações (RAGAS). Resposta sem afirmação vale 1
                   se relatar corretamente a ausência de dados.
    Relevance      juiz de outra família: de 0 a 1, a resposta atende à pergunta de forma direta e completa.
    Números sem origem   verificação determinística (utils.ungrounded_numbers): respostas com algum número
                   que não sai dos dados, do recorte nem da pergunta.
    Latência       tempo da chamada ao agente.
Estratos pelo formato do resultado: vazio ou zero, valor único, lista curta (2 a 3 linhas) e tabela (4 ou mais).

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\AnalysisAgent\\eval_analysis_agent.py
    venv\\Scripts\\python.exe data\\evaluation\\AnalysisAgent\\eval_analysis_agent.py --limit 5
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUTPUT_DIR = BASE / "output"

FAITH_PROMPT = (
    "Você audita a fidelidade factual de respostas sobre sinistros de trânsito.\n\n"
    "PERGUNTA: {question}\nRECORTE DA BUSCA (filtros aplicados): {params}\nDADOS RETORNADOS PELO BANCO: {results}\n\n"
    "RESPOSTA A AUDITAR:\n{answer}\n\n"
    "Extraia cada afirmação factual da resposta (números, nomes, locais, períodos, categorias, comparações). "
    "Uma afirmação é sustentada quando sai dos DADOS ou do RECORTE: os filtros do recorte valem como fato "
    "('em 2023', 'em São José'). Sinistro, acidente e ocorrência são sinônimos. Números arredondados ou "
    "formatados (1.706 ou 1706; 13,4%) contam como o mesmo valor. Não é sustentada a afirmação que inventa "
    "número, causa, tendência ou comparação que os dados não trazem. Se os dados vierem vazios ou zerados, "
    "a resposta deve dizer que não houve casos.\n"
    "Responda só com JSON: {{\"total_afirmacoes\": <int>, \"afirmacoes_sustentadas\": <int>, \"justificativa\": \"...\"}}"
)
RELEV_PROMPT = (
    "Você avalia se uma resposta atende à pergunta de um usuário sobre sinistros de trânsito.\n\n"
    "PERGUNTA: {question}\nDADOS DISPONÍVEIS (o que o banco devolveu): {results}\nRESPOSTA:\n{answer}\n\n"
    "Julgue a resposta diante dos DADOS: se eles trazem menos itens do que a pergunta pede (um só município, "
    "quatro causas quando se pediram cinco) ou nenhum, a resposta que apresenta o que há, ou diz que não houve "
    "casos, responde à pergunta; não a penalize pelo que o banco não tem.\n"
    "Nota de 0 a 1: 1,0 responde exatamente o que foi pedido, de forma direta; 0,7 a 0,9 responde, mas com "
    "excesso ou repetição; 0,3 a 0,6 responde só parte do que os dados permitem (omite um item comparado, foca "
    "em métrica secundária); 0 a 0,2 não responde, é evasiva ou é mensagem de erro.\n"
    "Responda só com JSON, justificativa em até 25 palavras: {{\"nota\": <número de 0 a 1>, \"justificativa\": \"...\"}}"
)


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


def invoke_with_retry(chain, payload, attempts=6):
    """O plano gratuito do Groq limita tokens por minuto (erro 429): espera e tenta de novo."""
    for k in range(attempts):
        try:
            return chain.invoke(payload)
        except Exception as exc:
            if "429" not in str(exc) or k == attempts - 1:
                raise
            time.sleep(15 * (k + 1))


def shape(rows):
    if not rows or all(all(v in (None, 0) for v in r.values()) for r in rows if isinstance(r, dict)):
        return "vazio ou zero"
    if len(rows) == 1:
        return "valor único"
    return "lista curta" if len(rows) <= 3 else "tabela"


def main():
    parser = argparse.ArgumentParser(description="Avalia o AnalysisAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só os N primeiros itens.")
    parser.add_argument("--rejudge", help="CSV salvo: reaproveita as respostas do agente e só refaz os julgamentos.")
    parser.add_argument("--regen", nargs="*", default=[], help="Com --rejudge, itens cuja resposta é gerada de novo.")
    parser.add_argument("--so-relevancia", action="store_true",
                        help="Com --rejudge, mantém a fidelidade salva e refaz só a relevância (itens não regerados).")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "data" / "evaluation" / "SanityCheck"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from config import llm_judge, neo4j_driver
        from utils import execute_cypher_query, ungrounded_numbers
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
    from build_gold_sanity import LEGIT_ZERO

    items = [{"id": x["id"], "question": x["question"], "query": x["gold_query"], "params": x["params"]}
             for x in json.load(open(RANKER, encoding="utf-8"))]
    items += [{"id": f"ZERO-{gid}", "question": q, "query": query, "params": p} for gid, q, query, p in LEGIT_ZERO]
    if args.limit:
        items = items[:args.limit]
    agent = AGENT_TOOLS["final_analyzer"]
    # Sem o bloco de raciocínio do Qwen: a nota sai direto e o limite de tokens por minuto do Groq rende mais.
    judge = llm_judge.bind(reasoning_effort="none") if type(llm_judge).__name__ == "ChatGroq" else llm_judge
    faith = ChatPromptTemplate.from_template(FAITH_PROMPT) | judge | StrOutputParser()
    relev = ChatPromptTemplate.from_template(RELEV_PROMPT) | judge | StrOutputParser()

    saved = {}
    if args.rejudge:
        with open(args.rejudge, encoding="utf-8-sig") as f:
            saved = {r["id"]: r for r in csv.DictReader(f)}

    rows = []
    for item in items:
        results = execute_cypher_query(neo4j_driver, item["query"], item["params"]).get("response") or []
        params = {k: v for k, v in item["params"].items() if re.search(rf"\${re.escape(k)}\b", item["query"])}
        if item["id"] in saved and item["id"] not in args.regen:
            answer, latency = saved[item["id"]]["resposta"], float(saved[item["id"]]["latencia_ms"])
        else:
            t0 = time.time()
            answer = agent.execute_task(question=item["question"], results=results, query=item["query"], params=params).get("analysis", "")
            latency = (time.time() - t0) * 1000
        payload = {"question": item["question"], "params": json.dumps(params, ensure_ascii=False, default=str),
                   "results": json.dumps(results[:200], ensure_ascii=False, default=str), "answer": answer}
        f_score = r_score = None
        f_note = r_note = ""
        keep = args.so_relevancia and item["id"] in saved and item["id"] not in args.regen and saved[item["id"]]["faithfulness"] != ""
        if keep:
            f_score, f_note = float(saved[item["id"]]["faithfulness"]), saved[item["id"]]["juiz_fidelidade"]
        else:
            try:
                f = parse_json(invoke_with_retry(faith, payload))
                total, ok = int(f.get("total_afirmacoes", 0)), int(f.get("afirmacoes_sustentadas", 0))
                f_score, f_note = (min(1.0, ok / total) if total else 1.0), f.get("justificativa", "")
            except Exception as exc:
                f_note = f"juiz falhou: {exc}"
        try:
            r = parse_json(invoke_with_retry(relev, payload))
            r_score, r_note = max(0.0, min(1.0, float(str(r.get("nota")).replace(",", ".")))), r.get("justificativa", "")
        except Exception as exc:
            r_note = f"juiz falhou: {exc}"
        unsupported = ungrounded_numbers(answer, results, params, item["question"])
        rows.append({"id": item["id"], "estrato": shape(results), "linhas": len(results), "latencia_ms": round(latency, 1),
                     "faithfulness": f_score, "relevance": r_score, "numeros_sem_origem": ", ".join(unsupported),
                     "resposta": answer, "juiz_fidelidade": f_note[:500], "juiz_relevancia": r_note[:500]})
        print(f"[{item['id']}] {rows[-1]['estrato']:<13} F={f_score} R={r_score} sem_origem={len(unsupported)} {latency:.0f} ms", flush=True)

    def block(rs):
        fs = [r["faithfulness"] for r in rs if r["faithfulness"] is not None]
        rv = [r["relevance"] for r in rs if r["relevance"] is not None]
        lat = [r["latencia_ms"] for r in rs]
        return {"n": len(rs), "Faithfulness": round(100 * sum(fs) / len(fs), 2) if fs else None,
                "Relevance": round(100 * sum(rv) / len(rv), 2) if rv else None,
                "Respostas_com_numero_sem_origem": sum(bool(r["numeros_sem_origem"]) for r in rs),
                "Latencia_media_ms": round(statistics.mean(lat), 1),
                "Latencia_p95_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1),
                "Julgamentos_falhos": len(rs) - len(fs) + len(rs) - len(rv)}

    by = defaultdict(list)
    for r in rows:
        by[r["estrato"]].append(r)
    metrics = {"Geral": block(rows), **{k: block(v) for k, v in sorted(by.items())}}
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"analysis_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"analysis_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
