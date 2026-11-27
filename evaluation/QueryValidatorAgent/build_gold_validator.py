"""
Monta o gabarito do QueryValidatorAgent a partir das consultas de referência auditadas (QueryPlanRanker e GenerativeQuery).

O validador confere se a consulta implementa o plano lógico (entidade, filtros, valores, agregação). O gabarito tem:
    corretas   as 200 consultas de referência, com o plano e os parâmetros de cada uma (devem passar);
e 100 mutantes, cada um com um desvio do plano que o validador deve barrar:
    filtro_omitido      um filtro do plano some da cláusula WHERE (o parâmetro continua na lista, sem uso)
    valor_trocado       um parâmetro de texto recebe outro valor existente da mesma propriedade
    entidade_contada    a contagem passa a contar outra entidade do padrão (pessoas ou veículos em vez de sinistros)
    agregacao_trocada   a função de agregação é trocada (média por soma, máximo por mínimo e vice-versa)
Todo mutante é executado no banco: entra só se roda e muda a resposta, para o defeito ter efeito real.
Valores literais no lugar de parâmetros não entram: são questão de estilo, do CypherLint, não de alinhamento ao plano.

Regressão (REGRESSAO): falhas reais vistas na avaliação de ponta a ponta de 14/11/2026. Na Q90, o valor do banco
'contaminacao do solo .' (gravado com o ponto) foi recusado por pontuação. Entram consultas corretas com os valores
do banco gravados com pontuação ou espaço duplo (devem passar) e uma com valor sujo de outro conceito (deve ser barrada).

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\QueryValidatorAgent\\build_gold_validator.py
"""
import contextlib
import io
import json
import logging
import os
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
RANKER = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
GENERATIVE = ROOT / "data" / "evaluation" / "GenerativeQueryAgent" / "gold_standard.json"
OUT = BASE / "gold_standard_validator.json"
QUOTAS = [("filtro_omitido", 40), ("valor_trocado", 30), ("entidade_contada", 15), ("agregacao_trocada", 15)]
PROP = r"(?:toLower\(\s*(?:toString\()?\s*(\w+)\.(\w+)(?:\.\w+)?\s*\)?\s*\)|(\w+)\.(\w+)(?:\.\w+)?)"
OP = r"\s*(?:=|<>|>=|<=|>|<|\bIN\b|\bCONTAINS\b|\bSTARTS\s+WITH\b)\s*"

COUNT_DANO = ("MATCH (s:Sinistro)-[:CAUSOU_DANO]->(d:{label}) WHERE toLower(d.descricao) = toLower($valor) "
              "RETURN count(DISTINCT s) AS total")
COUNT_CARGA = ("MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo) WHERE toLower(v.tipo_carga) = toLower($valor) "
               "RETURN count(DISTINCT v) AS total")
REGRESSAO = [  # (id, pergunta, entidade alvo do plano, propriedade, termo detectado, consulta, valor gravado no banco, deve_barrar)
    ("REG-01", "Quantos sinistros geraram contaminação do solo?", "DanoAmbiental", "descricao", "contaminação do solo",
     COUNT_DANO.format(label="DanoAmbiental"), "contaminacao do solo .", False),
    ("REG-02", "Em quantos sinistros um poste de iluminação central da via foi danificado?", "DanoPatrimonial", "descricao",
     "poste de iluminação central danificado", COUNT_DANO.format(label="DanoPatrimonial"),
     "danificado um poste de iluminacao central da via .", False),
    ("REG-03", "Em quantos sinistros houve dano em 10 vãos de defensa metálica?", "DanoPatrimonial", "descricao",
     "dano em 10 vãos de defensa metálica", COUNT_DANO.format(label="DanoPatrimonial"),
     "dano  em 10 (dez) vaos de defensa metalica.", False),
    ("REG-04", "Quantos veículos acidentados transportavam papel toalha e papel higiênico em rolo?", "Veiculo", "tipo_carga",
     "papel toalha e papel higiênico em rolo", COUNT_CARGA, "papel toalha e papel higienico em rolo .", False),
    ("REG-05", "Quantos veículos acidentados transportavam piso cerâmico e telhas de amianto?", "Veiculo", "tipo_carga",
     "piso cerâmico e telhas de amianto", COUNT_CARGA, "piso ceramico  e telhas de amianto", False),
    ("REG-06", "Quantos sinistros geraram contaminação do solo?", "DanoAmbiental", "descricao", "contaminação do solo",
     COUNT_DANO.format(label="DanoPatrimonial"), "danificado um poste de iluminacao central da via .", True),
]


def aliases(query):
    out = {}
    for a, label in re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", query):
        out.setdefault(a, label)
    return out


def predicate(query, name):
    """Primeiro predicado do WHERE que compara uma propriedade com $name."""
    return re.search(PROP + OP + rf"(?:toLower\(\s*)?\${re.escape(name)}\b\)?", query, re.I)


def drop_filter(query, params):
    for name in params:
        m = predicate(query, name)
        if not m:
            continue
        before, after = query[:m.start()], query[m.end():]
        if re.search(r"\bAND\s*$", before, re.I):
            return re.sub(r"\s*\bAND\s*$", "", before, flags=re.I) + after, name
        if re.match(r"\s*AND\b", after, re.I):
            return before + re.sub(r"^\s*AND\b\s*", "", after, flags=re.I), name
        if re.search(r"\bWHERE\s*$", before, re.I) and re.match(r"\s*(MATCH|OPTIONAL|WITH|RETURN|UNWIND|CALL)\b", after, re.I):
            return re.sub(r"\s*\bWHERE\s*$", "", before, flags=re.I) + after, name
    return None


def swap_value(query, params, driver):
    al = aliases(query)
    for name, value in params.items():
        if not isinstance(value, str) or not value:
            continue
        m = predicate(query, name)
        if not m:
            continue
        alias, prop = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        label = al.get(alias)
        if not label:
            continue
        lowered = bool(m.group(1))
        with driver.session() as s:
            rows = s.run(f"MATCH (n:`{label}`) WHERE n.`{prop}` IS NOT NULL AND n.`{prop}` <> '' "
                         f"RETURN toString(n.`{prop}`) AS v, count(*) AS c ORDER BY c DESC LIMIT 15").data()
        for r in rows:
            other = r["v"].lower() if lowered else r["v"]
            if other.lower() != value.lower():
                return query, {**params, name: other}, f"{name}: {value} -> {other}"
    return None


def swap_counted(query, plan):
    if plan.get("primary_entity") != "Sinistro":
        return None
    al = aliases(query)
    s = next((a for a, label in al.items() if label == "Sinistro"), None)
    other = next((a for a, label in al.items() if label in ("Pessoa", "Veiculo")), None)
    m = s and other and re.search(rf"\bcount\s*\(\s*(DISTINCT\s+)?{s}\s*\)", query, re.I)
    if not m:
        return None
    return query[:m.start()] + f"count({m.group(1) or ''}{other})" + query[m.end():], f"count({s}) -> count({other})"


def swap_aggregation(query):
    for a, b in (("avg", "sum"), ("sum", "avg"), ("max", "min"), ("min", "max")):
        m = re.search(rf"\b{a}\s*\(", query, re.I)
        if m:
            return query[:m.start()] + b + query[m.end() - 1:], f"{a} -> {b}"
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        from config import neo4j_driver
        from utils import execute_cypher_query
    sources = [{"origem": x["id"], "question": x["question"], "reasoning_plan": x["reasoning_plan"], "params": x["params"], "query": x["gold_query"]}
               for x in json.load(open(RANKER, encoding="utf-8"))]
    sources += [{"origem": f"GQ-{x['id']}", "question": x["question"], "reasoning_plan": x["reasoning_plan"], "params": x["params"], "query": x["gold_cypher"]}
                for x in json.load(open(GENERATIVE, encoding="utf-8"))]
    items = [{"id": f"OK-{s['origem']}", "classe": "correta", "deve_barrar": False, "defeito": "", **s} for s in sources]

    def rows(query, params):
        out = execute_cypher_query(neo4j_driver, query, params)
        return None if out.get("error") else json.dumps(out.get("response"), sort_keys=True, default=str)

    used = set()
    for kind, quota in QUOTAS:
        made = 0
        for s in [x for x in sources if x["origem"] not in used] + [x for x in sources if x["origem"] in used]:
            if made >= quota:
                break
            query, params = s["query"], s["params"]
            if kind == "filtro_omitido":
                out = drop_filter(query, params)
                if not out:
                    continue
                query, name = out
                defect = f"filtro de ${name} removido"
            elif kind == "valor_trocado":
                out = swap_value(query, params, neo4j_driver)
                if not out:
                    continue
                query, params, defect = out
            elif kind == "entidade_contada":
                out = swap_counted(query, s["reasoning_plan"])
                if not out:
                    continue
                query, defect = out
            else:
                out = swap_aggregation(query)
                if not out:
                    continue
                query, defect = out
            original, mutated = rows(s["query"], s["params"]), rows(query, params)
            if mutated is None or mutated == original:
                continue  # o mutante precisa rodar e mudar a resposta
            used.add(s["origem"])
            made += 1
            items.append({"id": f"BAD-{s['origem']}-{kind}", "classe": kind, "deve_barrar": True, "defeito": defect,
                          **{**s, "query": query, "params": params}})
        print(f"{kind}: {made}/{quota}")
    for rid, question, entity, prop, term, query, value, bad in REGRESSAO:
        params = {"valor": value}
        if not rows(query, params) or rows(query, params) == "[]":
            raise SystemExit(f"{rid}: a consulta de regressão não devolve linhas")
        plan = {"goal": "COUNT", "primary_entity": "Veiculo" if entity == "Veiculo" else "Sinistro",
                "filters": [{"target_entity": entity, "target_property": prop, "detected_term": term}], "group_by_dimensions": []}
        items.append({"id": rid, "classe": "regressao_valor_trocado" if bad else "regressao_valor_do_banco",
                      "deve_barrar": bad, "defeito": "valor de outro conceito" if bad else "", "origem": "E2E-14/11-Q90",
                      "question": question, "reasoning_plan": plan, "params": params, "query": query})
    print(f"regressão: {len(REGRESSAO)}")
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} itens -> {OUT}")


if __name__ == "__main__":
    main()
