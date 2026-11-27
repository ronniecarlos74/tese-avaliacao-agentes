"""
Monta o gabarito do CypherLint a partir do gabarito auditado do QueryPlanRanker.

Corretas (devem passar): as 100 consultas de referência, já conferidas contra o banco.
Defeituosas (devem ser barradas): cada uma das 100 recebe um único defeito injetado (teste por mutação),
de uma das classes abaixo (quando a classe não acha alvo nos itens ainda livres, repete uma origem). Cada mutante é conferido: ou não compila, ou o EXPLAIN aponta elemento fora do
banco, ou o resultado muda em relação à consulta correta (a mutação altera de fato a resposta).

    sintaxe                palavra-chave trocada (RETURN -> RETRUN)
    rotulo_inexistente     rótulo alucinado (Sinistro -> Acidente)
    relacao_inexistente    tipo de relação alucinado (ENVOLVE -> ENVOLVEU)
    propriedade_inexistente  propriedade que não existe em rótulo nenhum
    propriedade_outro_rotulo propriedade de outro rótulo da consulta (m.nome -> s.nome)
    produto_cartesiano     variável compartilhada renomeada num MATCH posterior, desligando o padrão
    media_com_fan_out      avg sobre atributo de entidade sem WITH DISTINCT depois de uma junção
    contagem_sem_distinct  count(DISTINCT x) -> count(x) numa consulta com junção (o resultado muda)

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe data\\evaluation\\CypherLint\\build_gold_lint.py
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
SOURCE = ROOT / "data" / "evaluation" / "QueryPlanRanker" / "gold_standard_query_ranker.json"
OUT = BASE / "cypher_lint_gold_standard.json"
SCHEMA = ROOT / "data" / "dicionario" / "nl2cypher_schema.json"

LABELS = {"Sinistro": "Acidente", "Pessoa": "Vitima", "Veiculo": "Automovel", "Municipio": "Cidade",
          "Localizacao": "Local", "TipoVeiculo": "TipoDeVeiculo", "Dia": "Data", "LeituraVolumetria": "Leitura",
          "Sensor": "Radar", "CausaPrincipal": "Causa", "CondicaoClimatica": "Clima", "Modelo": "ModeloVeiculo",
          "Fabricante": "Marca", "UF": "Estado", "Zona": "TipoZona", "FaseDia": "Fase", "TipoPavimento": "Pavimento"}
RELS = {"ENVOLVE": "ENVOLVEU", "OCORREU_EM": "OCORREU_NA", "OCORREU_NO_DIA": "NO_DIA", "É_DO_TIPO": "TEM_TIPO",
        "LOCALIZADA_EM": "FICA_EM", "TEM_CAUSA_PRINCIPAL": "TEM_CAUSA", "CONDUZ": "DIRIGE", "ENVOLVIDA_EM": "ENVOLVIDO_EM",
        "REGISTRADA_POR": "MEDIDA_POR", "TEVE_CONDICAO": "SOB_CONDICAO", "É_UM": "DO_MODELO", "FABRICADO_POR": "FEITO_POR",
        "PERTENCE_A": "PERTENCE", "CONTOU_VEICULO": "CONTOU", "ESTA_LOCALIZADO_EM": "INSTALADO_EM"}
QUOTAS = [("sintaxe", 12), ("rotulo_inexistente", 12), ("relacao_inexistente", 12), ("propriedade_inexistente", 13),
          ("propriedade_outro_rotulo", 13), ("produto_cartesiano", 15), ("media_com_fan_out", 3), ("contagem_sem_distinct", 21)]

# Casos de regressão da execução de ponta a ponta de 14/11/2026 (subconsultas de volume de Q92, Q93 e Q95).
_VOL_Q95 = ("MATCH (lv:LeituraVolumetria)-[:OCORREU_NO_DIA]->(d:Dia), (lv)-[:REGISTRADA_POR]->(s:Sensor)-[:ESTA_LOCALIZADO_EM]->(ls:LocalSensor)\n"
            "WHERE d.data.year = toInteger($ano)\n  AND toLower(toString(ls.rodovia)) = toLower(toString({rodovia}))\n"
            "  AND ls.km >= toFloat($localsensor_km)\n  AND ls.km <= 240.0\n"
            "RETURN d.data.year AS ano, d.data.month AS mes, sum(lv.volume) AS volume_total\nORDER BY ano, mes")
_Q95 = ("Em 2023, mês a mês, qual foi o volume total de veículos no intervalo entre os km 200,00 e 240,00 da BR-101?",
        {"goal": "TREND", "primary_entity": "LeituraVolumetria", "group_by_dimensions": ["Dia.data.month"]},
        {"ano": 2023, "rodovia_numero": "101", "localsensor_km": "200.0"})
_VOL_Q92 = ("MATCH (lv:LeituraVolumetria)-[:OCORREU_NO_DIA]->(d:Dia), {ligacao}(ls:LocalSensor)-[:PERTENCE_A]->(m:Municipio)\n"
            "WHERE d.data.year = toInteger($ano) AND d.data.month = toInteger($mes)\n"
            "  AND toLower(toString(m.nome)) = toLower(toString($municipio_nome))\n"
            "RETURN d.data AS data, sum(lv.volume) AS volume_total\nORDER BY data")
_Q92 = ("Qual é o volume total de veículos por dia em Palhoça durante janeiro de 2023?",
        {"goal": "TREND", "primary_entity": "LeituraVolumetria", "group_by_dimensions": ["Dia.data"]},
        {"municipio_nome": "palhoca", "ano": 2023, "mes": 1})
REGRESSAO = [  # (id, classe, deve_barrar, (pergunta, plano, parâmetros), consulta)
    # Parâmetro remontado com literal: 'br-' + '101' = 'br-101', o valor gravado em LocalSensor.rodovia.
    ("REG-Q95-literal", "correta", False, _Q95, _VOL_Q95.replace("{rodovia}", "'br-' + $rodovia_numero")),
    # O mesmo parâmetro comparado sem adaptação ('101' contra 'br-101') não encontra nada e continua barrado.
    ("REG-Q95-rotulo", "parametro_outro_rotulo", True, _Q95, _VOL_Q95.replace("{rodovia}", "$rodovia_numero")),
    ("REG-Q93-rotulo", "parametro_outro_rotulo", True,
     ("Quantos sinistros com motos ocorreram em 2023?", {"goal": "COUNT", "primary_entity": "Sinistro"},
      {"tipoveiculocontado_tipo": "moto", "ano": 2023}),
     "MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo)-[:É_DO_TIPO]->(tv:TipoVeiculo), (s)-[:OCORREU_NO_DIA]->(d:Dia)\n"
     "WHERE toLower(toString(tv.tipo)) = toLower(toString($tipoveiculocontado_tipo)) AND d.data.year = toInteger($ano)\n"
     "RETURN count(DISTINCT s) AS total"),
    # Plano estrutural sem o sensor entre a leitura e o local (Q92): produto cartesiano, barrado; ligado, aprovado.
    ("REG-Q92-desligada", "produto_cartesiano", True, _Q92, _VOL_Q92.replace("{ligacao}", "")),
    ("REG-Q92-ligada", "correta", False, _Q92,
     _VOL_Q92.replace("{ligacao}", "(lv)-[:REGISTRADA_POR]->(sen:Sensor)-[:ESTA_LOCALIZADO_EM]->")),
]


def regression_items():
    return [{"id": i, "origem": i.split("-")[1], "classe": c, "deve_barrar": bad, "question": q, "reasoning_plan": plan,
             "params": params, "query": query} for i, c, bad, (q, plan, params), query in REGRESSAO]


PCT = "round(100.0 * parte / todo, 2) AS percentual"
CONTRACT = {
    "QPR-030": "MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo)-[:É_DO_TIPO]->(tv:TipoVeiculo) WHERE toLower(s.tipo_sinistro) = $sinistro_tipo_sinistro "
               "WITH count(DISTINCT v) AS todo, count(DISTINCT CASE WHEN toLower(tv.tipo) = $tipo_veiculo THEN v END) AS parte "
               f"RETURN todo, parte, {PCT}",
    "QPR-048": "MATCH (p:Pessoa) WHERE toLower(p.tipo_envolvido) = $tipo_envolvido AND p.uf_habilitacao IS NOT NULL "
               "WITH p.uf_habilitacao AS uf, count(DISTINCT p) AS todo, count(DISTINCT CASE WHEN p.motorista_profissional = $profissional THEN p END) AS parte "
               f"RETURN uf, todo, parte, {PCT}",
    "QPR-070": "MATCH (p:Pessoa)-[:ENVOLVIDA_EM]->(s:Sinistro)-[:OCORREU_EM]->(l:Localizacao)-[:TIPO_DE_ZONA]->(z:Zona) "
               "WHERE toLower(p.tipo_envolvido) = $tipo_envolvido AND toLower(p.estado_fisico) = $estado_fisico "
               "WITH z.tipo AS zona, count(DISTINCT p) AS parte WITH collect({zona: zona, parte: parte}) AS linhas, sum(parte) AS todo "
               "UNWIND linhas AS linha RETURN linha.zona AS zona, todo, linha.parte AS parte, round(100.0 * linha.parte / todo, 2) AS percentual",
    "QPR-073": "MATCH (s:Sinistro)-[:TEVE_CONDICAO]->(cm:CondicaoClimatica) WHERE toLower(cm.tipo) = $condicao "
               "MATCH (s)-[:ENVOLVE]->(v:Veiculo)-[:É_UM]->(:Modelo)-[:FABRICADO_POR]->(fb:Fabricante) "
               "WITH fb.nome AS fabricante, count(DISTINCT v) AS todo, count(DISTINCT CASE WHEN v.encaminhamento_veiculo = $recolhido THEN v END) AS parte "
               f"RETURN fabricante, todo, parte, {PCT}",
    "QPR-077": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao)-[:POSSUI_ESTRUTURA]->(ev:EstruturaVia) WHERE toLower(ev.tipo) IN $estrutura_lista "
               "WITH DISTINCT s WITH count(s) AS todo, count(CASE WHEN EXISTS { MATCH (s)-[:ENVOLVE]->(:Veiculo)-[:REALIZAVA]->(m:Manobra) "
               f"WHERE toLower(m.tipo) CONTAINS $manobra }} THEN 1 END) AS parte RETURN todo, parte, {PCT}",
    "QPR-080": "MATCH (p:Pessoa)-[:PASSAGEIRO_EM|CONDUZ]->(v:Veiculo)-[:TEM_CATEGORIA]->(cv:CategoriaVeiculo) "
               "WHERE toLower(p.estado_fisico) = $estado_fisico AND p.uso_cinto IS NOT NULL "
               "WITH cv.tipo AS categoria, count(DISTINCT p) AS todo, count(DISTINCT CASE WHEN p.uso_cinto = $uso_cinto THEN p END) AS parte "
               f"RETURN categoria, todo, parte, {PCT}",
    "QPR-081": "MATCH (s:Sinistro)-[:OCORREU_NA_FASE]->(fd:FaseDia) WITH fd.fase AS fase, count(DISTINCT s) AS todo, "
               "count(DISTINCT CASE WHEN toLower(s.classificacao_acidente) = $classificacao THEN s END) AS parte "
               f"RETURN fase, todo, parte, {PCT}",
    "QPR-087": "MATCH (s:Sinistro)-[:TEVE_CONDICAO_PISTA]->(cp:CondicaoPista) WHERE toLower(cp.tipo) = $condicao_pista "
               "MATCH (s)-[:ENVOLVE]->(v:Veiculo)-[:É_DO_TIPO]->(tv:TipoVeiculo) "
               "WITH count(DISTINCT v) AS todo, count(DISTINCT CASE WHEN toLower(tv.tipo) = $tipo_veiculo THEN v END) AS parte "
               f"RETURN todo, parte, {PCT}",
    "QPR-091": "MATCH (s:Sinistro)-[:RECEBEU_APOIO]->(aoo:ApoioOutrosOrgaos) WHERE toLower(aoo.tipo_orgao) = $orgao WITH DISTINCT s "
               "WITH count(s) AS todo, count(CASE WHEN EXISTS { MATCH (s)-[:ENVOLVE]->(p:Pessoa) WHERE p.uso_cinto = $cinto "
               f"AND toLower(p.tipo_envolvido) = $tipo_envolvido }} THEN 1 END) AS parte RETURN todo, parte, {PCT}",
    "QPR-098": "MATCH (s:Sinistro)-[:OCORREU_NO_DIA]->(d:Dia) WHERE d.data.year = $ano MATCH (s)-[:OCORREU_EM]->(:Localizacao)-[:TIPO_DE_ZONA]->(z:Zona) "
               "WITH z.tipo AS zona, count(DISTINCT s) AS todo, count(DISTINCT CASE WHEN EXISTS { MATCH (s)-[:TEM_CAUSA_PRINCIPAL]->(cp:CausaPrincipal) "
               f"WHERE toLower(cp.descricao) = $causa }} THEN s END) AS parte RETURN zona, todo, parte, {PCT}",
}


def aliases(query):
    out = {}
    for a, label in re.findall(r"\(\s*(\w+)\s*:\s*`?(\w+)`?", query):
        out.setdefault(a, label)
    return out


def mutate(kind, q, props):
    al = aliases(q)
    if kind == "sintaxe":
        return re.sub(r"\bRETURN\b", "RETRUN", q, count=1) if "RETURN" in q else None
    if kind == "rotulo_inexistente":
        for label, fake in LABELS.items():
            if re.search(rf":{label}\b", q):
                return re.sub(rf":{label}\b", f":{fake}", q, count=1)
    if kind == "relacao_inexistente":
        for rel, fake in RELS.items():
            if f":{rel}]" in q:
                return q.replace(f":{rel}]", f":{fake}]", 1)
    if kind == "propriedade_inexistente":
        all_props = {p for ps in props.values() for p in ps}
        for a, p in re.findall(r"\b(\w+)\.(\w+)\b", q):
            if al.get(a) in props and p in props[al[a]]:
                fake = {"tipo_sinistro": "tipo_acidente", "estado_fisico": "gravidade", "nome": "nome_oficial",
                        "tipo": "categoria", "tipo_envolvido": "papel", "sigla": "uf"}.get(p, p + "_desc")
                if fake not in all_props:
                    return re.sub(rf"\b{a}\.{p}\b", f"{a}.{fake}", q, count=1)
    if kind == "propriedade_outro_rotulo":
        for a, p in re.findall(r"\b(\w+)\.(\w+)\b", q):
            for b, label in al.items():
                if b != a and label in props and p not in props[label] and al.get(a) in props:
                    return re.sub(rf"\b{a}\.{p}\b", f"{b}.{p}", q, count=1)
    if kind == "produto_cartesiano":
        seen = set()
        for clause in re.finditer(r"\bMATCH\s+\((\w+)\)", q):
            var = clause.group(1)
            if var in al and q.index(f"({var}") < clause.start():
                return q[:clause.start(1)] + var + "_x" + q[clause.end(1):]
    if kind == "media_com_fan_out":
        if re.search(r"avg\(", q, re.I) and "WITH DISTINCT p " in q:
            return q.replace("WITH DISTINCT p ", "", 1)
    if kind == "contagem_sem_distinct":
        if len(al) >= 2:
            m = re.search(r"count\(DISTINCT (\w+)\)", q, re.I)
            if m:
                return q[:m.start()] + f"count({m.group(1)})" + q[m.end():]
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        from config import neo4j_driver
        from utils import execute_cypher_query, schema_violations
    sys.path.insert(0, str(ROOT / "data" / "evaluation" / "QueryPlanRanker"))
    from eval_QueryPlanRanker import norm_columns

    schema = json.load(open(SCHEMA, encoding="utf-8"))
    props = {n["label"]: {p["name"] for p in n["properties"]} for n in schema["nodes"]}
    source = json.load(open(SOURCE, encoding="utf-8"))
    # Perguntas de proporção: no fluxo, a consulta deve devolver parte, todo e percentual (contrato do
    # CypherLint). O gabarito do QueryPlanRanker traz só o percentual; aqui vale a forma exigida pelo sistema.
    for x in source:
        if x["id"] in CONTRACT:
            x["gold_query"] = CONTRACT[x["id"]]
    # Mutante de média com fan-out a partir da QPR-058 (média sem junção): a junção com Sinistro repete pessoas.
    extra = next(x for x in source if x["id"] == "QPR-058")

    def result(query, params):
        r = execute_cypher_query(neo4j_driver, query, params)
        return None if r.get("error") else norm_columns(r.get("response") or [])

    items = [{"id": f"OK-{x['id'][4:]}", "origem": x["id"], "classe": "correta", "deve_barrar": False,
              "question": x["question"], "reasoning_plan": x["reasoning_plan"], "params": x["params"], "query": x["gold_query"]}
             for x in source]
    used = set()
    for kind, quota in QUOTAS:
        made = 0
        # Prefere itens ainda sem mutante; depois aceita repetir a origem com outra classe de defeito.
        pool = [x for x in source if x["id"] not in used] + [x for x in source if x["id"] in used]
        if kind == "media_com_fan_out":
            pool = [x for x in source if x["id"] in ("QPR-061", "QPR-094")] + [extra]
        for x in pool:
            if made >= quota:
                break
            if kind == "media_com_fan_out" and x["id"] == "QPR-058":
                bad = x["gold_query"].replace("MATCH (p:Pessoa)", "MATCH (p:Pessoa)-[:ENVOLVIDA_EM]->(:Sinistro)", 1)
            else:
                bad = mutate(kind, x["gold_query"], props)
            if not bad or bad == x["gold_query"]:
                continue
            # O mutante precisa mudar a resposta: não compilar, ser acusado pelo EXPLAIN, ou devolver outro resultado.
            if kind in ("contagem_sem_distinct", "media_com_fan_out"):
                if result(bad, x["params"]) == result(x["gold_query"], x["params"]):
                    continue
            elif kind == "produto_cartesiano":
                pass  # não executa: o produto cartesiano pode ter bilhões de linhas; a mudança de semântica é por construção
            elif not schema_violations(neo4j_driver, bad, x["params"], schema) and result(bad, x["params"]) == result(x["gold_query"], x["params"]):
                continue
            used.add(x["id"])
            made += 1
            items.append({"id": f"BAD-{x['id'][4:]}-{kind}", "origem": x["id"], "classe": kind, "deve_barrar": True,
                          "question": x["question"], "reasoning_plan": x["reasoning_plan"], "params": x["params"], "query": bad})
        print(f"{kind}: {made}/{quota}")
    items += regression_items()
    json.dump(items, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} itens: {sum(not i['deve_barrar'] for i in items)} corretos, {sum(i['deve_barrar'] for i in items)} defeituosos -> {OUT}")


if __name__ == "__main__":
    main()
