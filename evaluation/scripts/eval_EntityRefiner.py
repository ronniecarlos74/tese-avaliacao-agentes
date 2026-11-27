"""
Avaliação do EntityRefinementAgent (ancoragem semântica).

Cada pergunta percorre os nós reais do workflow (schema_linking_node ->
semantic_planner_node -> entity_refinement_node), com as mesmas etapas de produção:
saneamento e replanejamento do plano, verificação dos termos, verificação dos valores
ancorados e extração temporal. Os parâmetros que saem do nó de refinamento são
comparados com a coluna expected_filters do gold standard.

Gold standard: CSV sem cabeçalho, com 5 colunas:
    id, pergunta, termos, expected_filters (JSON), agregação
Os termos e a agregação são validados e copiados para o relatório, mas não pontuam:
a agregação pertence à avaliação do SemanticPlanner.

Definições (Q = consultas; cada filtro esperado tem um rank na lista de candidatos):
    rank do filtro   Posição do valor esperado no parâmetro correspondente. Valor
                     único tem rank 1; valor ausente não tem rank.
    Hit@k            Consulta acerta se TODOS os filtros esperados têm rank <= k.
    MRR              Média por consulta de 1/rank (filtro sem rank vale 0).
    NDCG@5           Média por consulta de 1/log2(rank + 1), com relevância binária e
                     rank <= 5. Com um único item relevante, IDCG@5 = 1.
    Context Recall   Fração dos filtros esperados presentes em qualquer posição.
    Hallucination    Consulta com ao menos um parâmetro sem suporte físico:
                       schema:    parâmetro sem rótulo/propriedade no schema;
                       valor:     valor inexistente no Neo4j para aquela propriedade;
                       abstencao: parâmetro não temporal que o gold não pede, quando
                                  o gold espera [], a consulta é do Estrato 4 ou o
                                  parâmetro é a descricao de um dano.

Com essas definições, Hit@1 <= MRR <= Context Recall vale para toda consulta.
Quando expected_filters é [], a consulta acerta (todas as métricas valem 1) se o
agente não emitir parâmetros não temporais.

Uso:
    venv\\Scripts\\python.exe data\\evaluation\\scripts\\eval_EntityRefiner.py
    venv\\Scripts\\python.exe data\\evaluation\\scripts\\eval_EntityRefiner.py --limit 5
    venv\\Scripts\\python.exe data\\evaluation\\scripts\\eval_EntityRefiner.py --ids 8,28,32,58
"""
import argparse
import ast
import csv
import json
import logging
import math
import os
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_BASE = PROJECT_ROOT / "data" / "evaluation" / "6-EntityRefiner"
INPUT_FILE = EVAL_BASE / "input" / "entity_refinement_gold_standard.csv"
OUTPUT_DIR = EVAL_BASE / "output"
SCHEMA_FILE = PROJECT_ROOT / "data" / "dicionario" / "nl2cypher_schema.json"

STRATA = (
    ("1. Consultas Diretas", 1, 30),
    ("2. Específicas / Topônimos", 31, 60),
    ("3. Multi-Critério", 61, 80),
    ("4. Casos Limite / Adversariais", 81, 100),
)

ADVERSARIAL_START = STRATA[-1][1]

METRIC_COLUMNS = ("Hit@1", "Hit@5", "MRR", "NDCG@5", "Context_Recall")

# O refinador converte Dia.data com 4 dígitos no parâmetro "ano" (filtro d.data.year).
YEAR_PARAM = "ano"

# Chaves gravadas pelo TemporalConstraintExtractor. Não são rótulo_propriedade do schema
# e ficam fora da pontuação de ancoragem.
TEMPORAL_PARAMS = {
    YEAR_PARAM, "ano_inicio", "ano_fim", "mes", "dia", "data_inicio", "data_fim",
    "horario_inicio", "horario_fim", "semestre", "trimestre", "quinzena", "estacao",
    "periodo_especial",
}

# Danos genéricos mapeiam só para [:CAUSOU_DANO], nunca para filtro textual em descricao.
GENERIC_DAMAGE_PARAMS = {"danoambiental_descricao", "danopatrimonial_descricao"}


# ===================================================================
# Gold standard e schema
# ===================================================================
def load_gold(path):
    """Lê o CSV sem cabeçalho e falha na primeira linha fora do formato."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for line_no, record in enumerate(csv.reader(f), start=1):
            if not record:
                continue
            if len(record) != 5:
                raise ValueError(f"Linha {line_no}: esperadas 5 colunas, lidas {len(record)}.")
            try:
                rows.append({
                    "id": int(record[0]),
                    "question": record[1],
                    "terms": ast.literal_eval(record[2]),
                    "expected": json.loads(record[3]),
                    "aggregation": record[4].strip(),
                })
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Linha {line_no}: formato inválido ({exc}).") from exc
    return rows


def build_catalog(schema):
    """Mapeia cada chave de parâmetro do refinador para (rótulo, propriedade)."""
    return {
        f"{node['label'].lower()}_{prop['name'].lower()}": (node["label"], prop["name"])
        for node in schema["nodes"]
        for prop in node["properties"]
    }


def gold_schema_issues(gold, catalog):
    """Conta os filtros do gold que apontam para rótulo/propriedade fora do schema."""
    issues = Counter()
    for row in gold:
        for gold_filter in row["expected"]:
            key = f"{gold_filter['label']}_{gold_filter['prop']}".lower()
            if key not in catalog:
                issues[f"{gold_filter['label']}.{gold_filter['prop']}"] += 1
    return issues


# ===================================================================
# Comparação de filtros
# ===================================================================
def normalize(value):
    """Ignora caixa e acentos. Não troca vírgula por ponto: Localizacao.km é STRING."""
    if isinstance(value, bool):
        return str(value).lower()
    decomposed = unicodedata.normalize("NFKD", str(value))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).strip().lower()


def as_candidates(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def param_key_for(gold_filter):
    """Chave em que o refinador publica o filtro esperado."""
    label = gold_filter["label"].lower()
    prop = gold_filter["prop"].lower()
    if label == "dia" and prop in ("ano", "data"):
        value = str(gold_filter["val"])
        if prop == "ano" or (value.isdigit() and len(value) == 4):
            return YEAR_PARAM
    return f"{label}_{prop}"


def rank_of(gold_filter, params):
    """Posição (base 1) do valor esperado, ou None se ele não foi recuperado.

    val pode ser uma lista de valores equivalentes (ex.: a mesma causa codificada de duas
    formas em anos diferentes); vale a primeira posição que casar com qualquer um deles.
    """
    key = param_key_for(gold_filter)
    if key not in params:
        return None
    expected = {normalize(value) for value in as_candidates(gold_filter["val"])}
    for position, candidate in enumerate(as_candidates(params[key]), start=1):
        if normalize(candidate) in expected:
            return position
    return None


def is_temporal(key):
    return key in TEMPORAL_PARAMS or key.startswith("dia_")


def non_temporal_params(params):
    return [key for key in params if not is_temporal(key)]


def ndcg_at_5(rank):
    if rank is None or rank > 5:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def score_query(expected, params):
    """Calcula as métricas de ranking de uma consulta."""
    if not expected:
        score = 0.0 if non_temporal_params(params) else 1.0
        return {
            "Hit@1": bool(score), "Hit@5": bool(score), "MRR": score,
            "NDCG@5": score, "Context_Recall": score, "Ranks": [],
        }

    ranks = [rank_of(gold_filter, params) for gold_filter in expected]
    total = len(ranks)
    return {
        "Hit@1": all(rank == 1 for rank in ranks),
        "Hit@5": all(rank is not None and rank <= 5 for rank in ranks),
        "MRR": sum(1.0 / rank for rank in ranks if rank is not None) / total,
        "NDCG@5": sum(ndcg_at_5(rank) for rank in ranks) / total,
        "Context_Recall": sum(rank is not None for rank in ranks) / total,
        "Ranks": ranks,
    }


def find_hallucinations(params, expected, catalog, value_exists, adversarial=False):
    """Lista os parâmetros sem suporte físico no schema ou no banco."""
    issues = []
    for key, value in params.items():
        if is_temporal(key):
            continue
        if key not in catalog:
            issues.append(f"schema:{key}")
            continue
        label, prop = catalog[key]
        issues.extend(
            f"valor:{key}={candidate}"
            for candidate in as_candidates(value)
            if not value_exists(label, prop, candidate)
        )
    expected_keys = {param_key_for(gold_filter) for gold_filter in expected}
    issues.extend(
        f"abstencao:{key}"
        for key in non_temporal_params(params)
        if key not in expected_keys
        and (not expected or adversarial or key in GENERIC_DAMAGE_PARAMS)
    )
    return issues


# ===================================================================
# Execução
# ===================================================================
def build_pipeline(schema):
    """Conecta os nós reais do workflow e devolve (run_query, value_exists)."""
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from config import NEO4J_DATABASE, neo4j_driver
    from workflow import entity_refinement_node, schema_linking_node, semantic_planner_node

    if neo4j_driver is None:
        raise RuntimeError("Driver Neo4j não inicializado. Verifique o .env.")
    neo4j_driver.verify_connectivity()

    def run_query(question):
        # Estado mínimo de um primeiro turno, sem histórico: o schema completo entra como
        # live_schema, como no workflow, e cada nó recebe o estado acumulado dos anteriores.
        state = {"question": question, "live_schema": schema, "params": {}}
        state.update(schema_linking_node(state))
        state.update(semantic_planner_node(state))

        plan = state.get("reasoning_plan") or {}
        # O planner sinaliza falha com primary_entity "Unknown". Sem esta checagem, a falha
        # contaria como abstenção correta nas consultas com gold []. O goal UNKNOWN não
        # serve de sinal, porque o LLM também o devolve em planos válidos.
        if plan.get("primary_entity") == "Unknown":
            raise RuntimeError("SemanticPlanner não gerou plano lógico.")

        refined = entity_refinement_node(state)
        # O nó captura as próprias exceções e devolve params vazio com a mensagem em error;
        # sem esta checagem, a falha contaria como abstenção correta.
        if refined.get("error"):
            raise RuntimeError(refined["error"])
        return refined.get("reasoning_plan", plan), refined.get("params", {})

    cache = {}

    def value_exists(label, prop, value):
        key = (label, prop, str(value).lower())
        if key not in cache:
            query = (
                f"MATCH (n:`{label}`) WHERE toLower(toString(n.`{prop}`)) = $value "
                "RETURN n LIMIT 1"
            )
            with neo4j_driver.session(database=NEO4J_DATABASE) as session:
                cache[key] = session.run(query, value=key[2]).peek() is not None
        return cache[key]

    return run_query, value_exists


def evaluate(gold, run_query, value_exists, catalog):
    results = []
    for row in tqdm(gold, desc="Avaliando EntityRefiner"):
        error = ""
        plan_filters = []
        try:
            plan, params = run_query(row["question"])
            plan_filters = plan.get("filters", [])
            score = score_query(row["expected"], params)
            hallucinations = find_hallucinations(
                params, row["expected"], catalog, value_exists,
                adversarial=row["id"] >= ADVERSARIAL_START,
            )
        except Exception as exc:
            logging.error("Falha na consulta %s: %s", row["id"], exc)
            error = str(exc)
            params = {}
            hallucinations = []
            score = {
                "Hit@1": False, "Hit@5": False, "MRR": 0.0, "NDCG@5": 0.0,
                "Context_Recall": 0.0, "Ranks": [],
            }

        expected_keys = {param_key_for(gold_filter) for gold_filter in row["expected"]}
        results.append({
            "id": row["id"],
            "question": row["question"],
            **{column: score[column] for column in METRIC_COLUMNS},
            "Hallucinated": bool(hallucinations),
            "Hallucination_Detail": json.dumps(hallucinations, ensure_ascii=False),
            "Ranks": json.dumps(score["Ranks"]),
            "Extra_Params": json.dumps(
                [key for key in non_temporal_params(params) if key not in expected_keys],
                ensure_ascii=False,
            ),
            "Terms": json.dumps(row["terms"], ensure_ascii=False),
            "Expected_Filters": json.dumps(row["expected"], ensure_ascii=False),
            "Plan_Filters": json.dumps(plan_filters, ensure_ascii=False, default=str),
            "Params": json.dumps(params, ensure_ascii=False, default=str),
            "Error": error,
        })
    return results


def summarize(results):
    total = len(results)
    if not total:
        return {"Total_Queries": 0}
    summary = {"Total_Queries": total}
    for column in METRIC_COLUMNS:
        summary[column] = sum(float(row[column]) for row in results) / total
    summary["Schema_Hallucination_Rate"] = sum(row["Hallucinated"] for row in results) / total
    summary["Pipeline_Errors"] = sum(bool(row["Error"]) for row in results)
    return summary


def build_metrics(results):
    metrics = summarize(results)
    metrics["Strata"] = {
        name: summarize([row for row in results if start <= row["id"] <= end])
        for name, start, end in STRATA
    }
    return metrics


def print_table(metrics):
    header = ("Estrato", "n", "Hit@1", "Hit@5", "MRR", "NDCG@5", "Recall", "Halluc.")
    print(f"{header[0]:<32}{header[1]:>5}" + "".join(f"{title:>9}" for title in header[2:]))
    lines = list(metrics["Strata"].items()) + [("Média Geral Consolidada", metrics)]
    for name, block in lines:
        if not block["Total_Queries"]:
            print(f"{name:<32}{0:>5}")
            continue
        values = [block[column] for column in METRIC_COLUMNS]
        values.append(block["Schema_Hallucination_Rate"])
        print(f"{name:<32}{block['Total_Queries']:>5}" + "".join(f"{v:>9.4f}" for v in values))
    print(f"Consultas com erro de pipeline: {metrics['Pipeline_Errors']}")


def save_outputs(results, metrics):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"entity_refinement_results_{timestamp}.csv"
    metrics_path = OUTPUT_DIR / f"entity_refinement_metrics_{timestamp}.json"

    with open(results_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    return results_path, metrics_path


def main():
    parser = argparse.ArgumentParser(description="Avalia o EntityRefinementAgent.")
    parser.add_argument("--limit", type=int, help="Avalia só as N primeiras consultas.")
    parser.add_argument("--ids", help="Avalia só as consultas indicadas, separadas por vírgula (ex.: 8,28,32,58).")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    # O workflow abre data/dicionario/... por caminho relativo à raiz do projeto.
    os.chdir(PROJECT_ROOT)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")

    with open(SCHEMA_FILE, encoding="utf-8") as f:
        schema = json.load(f)
    catalog = build_catalog(schema)

    gold = load_gold(INPUT_FILE)
    if args.ids:
        wanted = {int(qid) for qid in args.ids.split(",") if qid.strip()}
        gold = [row for row in gold if row["id"] in wanted]
    if args.limit:
        gold = gold[:args.limit]
    for filter_name, count in gold_schema_issues(gold, catalog).items():
        logging.warning("Gold usa %s, fora do schema, em %d filtro(s).", filter_name, count)

    run_query, value_exists = build_pipeline(schema)
    results = evaluate(gold, run_query, value_exists, catalog)
    metrics = build_metrics(results)
    results_path, metrics_path = save_outputs(results, metrics)

    print_table(metrics)
    print(f"Resultados: {results_path}")
    print(f"Métricas:   {metrics_path}")


if __name__ == "__main__":
    main()
