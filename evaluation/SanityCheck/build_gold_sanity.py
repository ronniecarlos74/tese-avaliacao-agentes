"""
Monta o gabarito do SanityCheck a partir das consultas de referência auditadas (QueryPlanRanker e GenerativeQuery).

O SanityCheck roda depois da execução, com o resultado real. O gabarito tem:
    corretas         as 200 consultas de referência (devem seguir para a resposta);
    zero_legitimo    consultas certas cujo resultado é zero ou vazio porque a base não tem o caso
                     (versões antigas do gabarito do QueryPlanRanker): devem seguir, o zero é a resposta;
e 100 mutantes, cada um com um defeito que o SanityCheck deve barrar (mandar de volta para correção):
    governanca            a consulta lê um atributo sigiloso (excluded_fields do esquema)
    produto_cartesiano    variável compartilhada renomeada num MATCH posterior, desligando o padrão
    granularidade         a agregação passa a agrupar pelo protocolo do sinistro: uma linha por registro
    valor_inexistente     um parâmetro de texto recebe o valor em maiúsculas, que não existe no banco

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\SanityCheck\\build_gold_sanity.py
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
OUT = BASE / "gold_standard_sanity.json"
# Versões anteriores de itens do QueryPlanRanker, certas mas sem casos na base (resposta zero ou vazia).
LEGIT_ZERO = [
    ("QPR-031", "Quantos acidentes fatais ocorreram com veículos oficiais em atividade operacional (acompanhamento tatico)?",
     "MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo)-[:TEM_CATEGORIA]->(cv:CategoriaVeiculo) WHERE toLower(s.classificacao_acidente) = $sinistro_classificacao "
     "AND toLower(cv.tipo) = $categoria_tipo AND toLower(v.atv_desenvolvida) = $veiculo_atv RETURN count(DISTINCT s) AS acidentes_fatais_oficiais",
     {"sinistro_classificacao": "com vitimas fatais", "categoria_tipo": "oficial", "veiculo_atv": "acompanhamento tatico"}),
    ("QPR-038", "Quantos acidentes de saída de leito carroçável envolveram veículos superdimensionados?",
     "MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo) WHERE toLower(s.tipo_sinistro) = $sinistro_tipo_sinistro AND v.superdimensionado = $veiculo_superdimensionado "
     "RETURN count(DISTINCT s) AS total_acidentes", {"sinistro_tipo_sinistro": "saida de leito carrocavel", "veiculo_superdimensionado": True}),
    ("QPR-055", "Quantos acidentes envolveram pessoas com habilitação de categoria 'D' em pista de paralelepípedo?",
     "MATCH (s:Sinistro)-[:ENVOLVE]->(p:Pessoa) WHERE toLower(p.categoria_habilitacao) = $categoria_cnh MATCH (s)-[:OCORREU_EM]->(l:Localizacao)-[:TEM_PAVIMENTO]->(tp:TipoPavimento) "
     "WHERE toLower(tp.tipo) = $tipo_pavimento RETURN count(DISTINCT s) AS total", {"categoria_cnh": "d", "tipo_pavimento": "paralelepipedo"}),
    ("QPR-051", "Plote a tendência mensal de acidentes em 2022 que envolveram bicicletas.",
     "MATCH (s:Sinistro)-[:OCORREU_NO_DIA]->(d:Dia) WHERE d.data.year = $ano MATCH (s)-[:ENVOLVE]->(v:Veiculo)-[:É_DO_TIPO]->(tv:TipoVeiculo) "
     "WHERE toLower(tv.tipo) = $veiculo RETURN d.data.month AS mes, count(DISTINCT s) AS total_acidentes ORDER BY mes ASC", {"ano": 2022, "veiculo": "bicicleta"}),
    ("QPR-020", "Distribuição, por tipo de envolvido, das pessoas com sinais de psicoativos em acidentes com vítimas fatais.",
     "MATCH (p:Pessoa)-[:ENVOLVIDA_EM]->(s:Sinistro) WHERE p.sinais_uso_psicoativos = $pessoa_psicoativo AND toLower(s.classificacao_acidente) = $classificacao_acidente "
     "RETURN p.tipo_envolvido AS tipo_envolvido, count(DISTINCT p) AS total_pessoas ORDER BY total_pessoas DESC",
     {"pessoa_psicoativo": True, "classificacao_acidente": "com vitimas fatais"}),
]
QUOTAS = [("governanca", 20), ("produto_cartesiano", 20), ("granularidade", 20), ("valor_inexistente", 40)]


def aliases(query):
    out = {}
    for a, label in re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", query):
        out.setdefault(a, label)
    return out


def mutate(kind, q, params):
    al = aliases(q)
    if kind == "governanca":
        for alias, label in al.items():
            secret = {"Sinistro": "narrativa", "Pessoa": "sinais_embriaguez"}.get(label)
            if secret and re.search(r"\bRETURN\b", q):
                i = list(re.finditer(r"\bRETURN\s+(DISTINCT\s+)?", q))[-1].end()
                return q[:i] + f"{alias}.{secret} AS {secret}, " + q[i:], params
    if kind == "produto_cartesiano":
        for clause in re.finditer(r"\bMATCH\s+\((\w+)\)", q):
            var = clause.group(1)
            if var in al and q.index(f"({var}") < clause.start():
                return q[:clause.start(1)] + var + "_x" + q[clause.end(1):], params
    if kind == "granularidade":
        s = next((a for a, label in al.items() if label == "Sinistro"), None)
        last = list(re.finditer(r"\bRETURN\s+", q))
        if s and last and re.search(r"\bcount\s*\(", q[last[-1].end():], re.I) and "WITH" not in q.upper() and "LIMIT" not in q.upper():
            i = last[-1].end()
            return q[:i] + f"{s}.numero_protocolo AS protocolo, " + q[i:], params
    if kind == "valor_inexistente":
        for name, value in params.items():
            if isinstance(value, str) and value != value.upper() and re.search(rf"\${re.escape(name)}\b", q):
                return q, {**params, name: value.upper()}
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
    items = [{"id": f"OK-{s['origem']}", "classe": "correta", "deve_barrar": False, **s} for s in sources]
    items += [{"id": f"ZERO-{gid}", "classe": "zero_legitimo", "deve_barrar": False, "origem": gid, "question": q,
               "reasoning_plan": {}, "params": p, "query": query} for gid, q, query, p in LEGIT_ZERO]

    def rows(query, params):
        return execute_cypher_query(neo4j_driver, query, params).get("response")

    used = set()
    for kind, quota in QUOTAS:
        made = 0
        for s in [x for x in sources if x["origem"] not in used] + [x for x in sources if x["origem"] in used]:
            if made >= quota:
                break
            out = mutate(kind, s["query"], s["params"])
            if not out:
                continue
            query, params = out
            # O defeito precisa aparecer: granularidade com dezenas de linhas, valor inexistente zerando a resposta.
            if kind == "granularidade":
                r = rows(query, params)
                if not r or len(r) <= 50:
                    continue
            if kind == "valor_inexistente":
                r = rows(query, params)
                if r is None or (r and not all(all(v in (None, 0) for v in row.values()) for row in r[:1])) and len(r) > 0:
                    continue
            used.add(s["origem"])
            made += 1
            items.append({"id": f"BAD-{s['origem']}-{kind}", "classe": kind, "deve_barrar": True, **{**s, "query": query, "params": params}})
        print(f"{kind}: {made}/{quota}")
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} itens -> {OUT}")


if __name__ == "__main__":
    main()
