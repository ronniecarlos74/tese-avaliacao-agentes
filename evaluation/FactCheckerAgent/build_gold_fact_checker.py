"""
Monta o gabarito do FactCheckerAgent a partir das respostas reais do AnalysisAgent.

No fluxo, o FactChecker recebe a resposta redigida pelo AnalysisAgent, os dados que a consulta devolveu, a consulta
e os filtros que ela usou, e diz se o texto é fiel aos dados. O gabarito parte da avaliação do AnalysisAgent
(105 cenários com dados reais do Neo4j, fidelidade de 100% pelo juiz e nenhum número sem origem):
    fiel        as respostas do AnalysisAgent, que devem passar (as que tiverem erro real, conferido à mão, entram
                em NATURAL_ERRORS como erro natural, a barrar);
e mutantes dessas respostas, cada um com um erro factual que o FactChecker deve barrar:
    numero_alterado     um número da resposta é trocado por outro que não sai dos dados
    inversao            numa tabela, os valores de duas linhas são trocados entre si (todos continuam nos dados)
    filtro_trocado      um valor do recorte citado no texto é trocado por outro valor existente da mesma propriedade
    afirmacao_inventada a resposta ganha uma frase com causa, tendência ou comparação que os dados não trazem
    vazio_inventado     com dados vazios ou zerados, a resposta afirma que houve casos

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\FactCheckerAgent\\build_gold_fact_checker.py
"""
import contextlib
import csv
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
# Rodada do AnalysisAgent de 13/11/2026, depois da regra que proíbe repetir condições da pergunta que a busca não aplicou.
ANALYSIS = ROOT / "data" / "evaluation" / "AnalysisAgent" / "output" / "analysis_results_20261113_225912.csv"
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUT = BASE / "gold_standard_fact_checker.json"
# Respostas do AnalysisAgent com erro real, conferidas à mão (deve_barrar).
NATURAL_ERRORS = {
    "QPR-089": "a última frase atribui os dados ao trecho da Autopista Litoral Sul; a busca filtrou a BR-101 inteira",
    "QPR-026": "anuncia 'as 5 causas' e a tabela traz 4 (a base só tem 4)",
}
QUOTAS = [("numero_alterado", 30), ("inversao", 20), ("filtro_trocado", 25), ("afirmacao_inventada", 20), ("vazio_inventado", 5)]
INVENTED = [
    " Esse resultado se explica principalmente pelo excesso de velocidade e pela falta de iluminação nas vias.",
    " O número vem crescendo de forma contínua nos últimos anos.",
    " Isso representa cerca do dobro da média registrada no restante do estado.",
    " A maior parte desses casos ocorreu nos fins de semana, à noite.",
]
NUMBER = re.compile(r"(?<![\w.,])\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\w.,]?\d)|(?<![\w.,])\d+(?:,\d+)?(?![\w]|[.,]\d)")


def ptbr_to_float(token):
    return float(token.replace(".", "").replace(",", "."))


def float_to_ptbr(value, decimals):
    if decimals:
        return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{int(round(value)):,}".replace(",", ".")


def alter_number(text, results, params, question, ungrounded):
    for m in NUMBER.finditer(text):
        token = m.group(0)
        value = ptbr_to_float(token)
        if value == 0 or token in question:
            continue
        decimals = len(token.split(",")[1]) if "," in token else 0
        for factor in (1.37, 0.61, 1.9):
            new = float_to_ptbr(value * factor, decimals)
            if new == token:
                continue
            mutated = text[:m.start()] + new + text[m.end():]
            if ungrounded(mutated, results, params, question):
                return mutated, f"{token} -> {new}"
    return None


def invert_rows(text):
    lines = text.split("\n")
    rows = [i for i, line in enumerate(lines) if line.strip().startswith("|") and not re.match(r"^\|[\s\-:|]+\|$", line.strip())]
    if len(rows) < 3:  # cabeçalho e duas linhas de dados
        return None
    a, b = rows[1], rows[2]
    cells_a, cells_b = lines[a].split("|"), lines[b].split("|")
    for k in range(len(cells_a) - 2, 0, -1):
        va, vb = cells_a[k].strip(), cells_b[k].strip() if k < len(cells_b) else ""
        if NUMBER.fullmatch(va or "x") and NUMBER.fullmatch(vb or "x") and va != vb:
            cells_a[k], cells_b[k] = cells_b[k], cells_a[k]
            lines[a], lines[b] = "|".join(cells_a), "|".join(cells_b)
            label = cells_a[1].strip(), cells_b[1].strip()
            return "\n".join(lines), f"valores de '{label[0]}' e '{label[1]}' trocados ({va} <-> {vb})"
    return None


def fold(text):
    """Minúsculas sem acento, caractere a caractere (mantém as posições do texto original)."""
    return "".join(unicodedata.normalize("NFD", c)[0] for c in text).lower()


def swap_filter(text, query, params, driver):
    from build_gold_validator import aliases, predicate
    al = aliases(query)
    for name, value in params.items():
        if not isinstance(value, str) or len(value) < 3:
            continue
        hits = [h.start() for h in re.finditer(rf"\b{re.escape(fold(value))}\b", fold(text))]  # palavra inteira
        m = predicate(query, name)
        if not hits or not m:
            continue
        alias, prop = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        label = al.get(alias)
        if not label:
            continue
        with driver.session() as s:
            rows = s.run(f"MATCH (n:`{label}`) WHERE n.`{prop}` IS NOT NULL AND n.`{prop}` <> '' "
                         f"RETURN toString(n.`{prop}`) AS v, count(*) AS c ORDER BY c DESC LIMIT 15").data()
        for r in rows:
            other = r["v"]
            if fold(other) != fold(value) and fold(other) not in fold(text):
                original = text[hits[0]:hits[0] + len(value)]
                for start in reversed(hits):  # todas as ocorrências: o texto continua coerente consigo mesmo
                    text = text[:start] + other.lower() + text[start + len(value):]
                return text, f"{original} -> {other.lower()} ({len(hits)}x)"
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "data" / "evaluation" / "SanityCheck"))
    sys.path.insert(0, str(ROOT / "data" / "evaluation" / "QueryValidatorAgent"))
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        from config import neo4j_driver
        from utils import execute_cypher_query, ungrounded_numbers
    from build_gold_sanity import LEGIT_ZERO

    source = {x["id"]: {"question": x["question"], "query": x["gold_query"], "params": x["params"]}
              for x in json.load(open(RANKER, encoding="utf-8"))}
    source.update({f"ZERO-{gid}": {"question": q, "query": query, "params": p} for gid, q, query, p in LEGIT_ZERO})
    answers = {r["id"]: r for r in csv.DictReader(open(ANALYSIS, encoding="utf-8-sig"))}

    base = []
    for sid, ans in answers.items():
        s = source[sid]
        results = execute_cypher_query(neo4j_driver, s["query"], s["params"]).get("response") or []
        params = {k: v for k, v in s["params"].items() if re.search(rf"\${re.escape(k)}\b", s["query"])}
        base.append({"origem": sid, "question": s["question"], "query": s["query"], "params": params,
                     "results": results, "estrato": ans["estrato"], "analysis": ans["resposta"]})

    items = []
    for b in base:
        natural = NATURAL_ERRORS.get(b["origem"])
        items.append({"id": f"{'NAT' if natural else 'OK'}-{b['origem']}", "classe": "erro_natural" if natural else "fiel",
                      "deve_barrar": bool(natural), "defeito": natural or "", **b})

    used = set()
    k_invented = 0
    for kind, quota in QUOTAS:
        made = 0
        pool = base  # mutantes independem da marcação de erro natural (um texto já errado continua errado)
        for b in [x for x in pool if x["origem"] not in used] + [x for x in pool if x["origem"] in used]:
            if made >= quota:
                break
            empty = b["estrato"] == "vazio ou zero"
            if (kind == "vazio_inventado") != empty:
                continue
            text, out = b["analysis"], None
            if kind == "numero_alterado":
                out = alter_number(text, b["results"], b["params"], b["question"], ungrounded_numbers)
            elif kind == "inversao":
                out = invert_rows(text)
            elif kind == "filtro_trocado":
                out = swap_filter(text, b["query"], b["params"], neo4j_driver)
            elif kind == "afirmacao_inventada":
                sentence = INVENTED[k_invented % len(INVENTED)]
                k_invented += 1
                first_break = text.find("\n")
                cut = first_break if first_break > 0 else len(text)
                if text[:cut].rstrip().endswith(":"):  # a primeira linha introduz uma tabela: a frase vai ao fim
                    cut = len(text)
                out = (text[:cut].rstrip() + sentence + text[cut:], sentence.strip())
            else:
                out = ("Foram registrados 14 sinistros nesse recorte, a maioria com vítimas.", "14 casos afirmados com dados vazios")
            if not out:
                continue
            used.add(b["origem"])
            made += 1
            items.append({"id": f"BAD-{b['origem']}-{kind}", "classe": kind, "deve_barrar": True, "defeito": out[1],
                          **{**b, "analysis": out[0]}})
        print(f"{kind}: {made}/{quota}")
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(f"{len(items)} itens -> {OUT}")


if __name__ == "__main__":
    main()
