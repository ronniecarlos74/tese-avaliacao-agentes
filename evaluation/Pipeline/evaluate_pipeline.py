import json
import os
import sys
import math
import time
import logging
import threading
import pandas as pd
from datetime import datetime
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

# ===================================================================
# 0. PYTHONPATH
# ===================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
src_path = os.path.join(project_root, "src")

if src_path not in sys.path:
    sys.path.insert(0, src_path)

logging.getLogger().setLevel(logging.INFO)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# ===================================================================
# 1. MÓDULOS DO PIPELINE
# ===================================================================
try:
    from config import neo4j_driver, llm_full, llm_judge
    from utils import execute_cypher_query
    from workflow import executar_workflow, app_langgraph, semantic_cache
except ImportError as e:
    print(f"❌ Erro crítico ao importar módulos da pasta src/: {e}")
    sys.exit(1)

# Tempo máximo por questão (segundos). Uma questão travada não pode parar a avaliação inteira.
QUESTION_TIMEOUT = int(os.environ.get("EVAL_TIMEOUT", "300"))


# ===================================================================
# SAÍDA DO TERMINAL GRAVADA EM ARQUIVO
# ===================================================================
class LoggerTee:
    def __init__(self, filename):
        self.terminal_out = sys.stdout
        self.terminal_err = sys.stderr
        self.log_file = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal_out.write(message)
        if not self.log_file.closed:
            self.log_file.write(message)
        self.flush()

    def flush(self):
        self.terminal_out.flush()
        self.terminal_err.flush()
        if not self.log_file.closed:
            self.log_file.flush()

    def close(self):
        if not self.log_file.closed:
            self.log_file.close()


# ===================================================================
# 2. CAMINHOS
# ===================================================================
schema_path = os.path.join(project_root, "data", "dicionario", "nl2cypher_schema.json")
EVAL_DIR = os.path.join(project_root, "data", "evaluation", "Pipeline")
GOLD_STANDARD_FILE = os.path.join(EVAL_DIR, "gold_standard_complete.json")
# Opcionais: EVAL_OUT_DIR grava os resultados em outra pasta; EVAL_IDS (ex.: "Q01,Q36,Q95") limita as perguntas.
OUT_DIR = os.environ.get("EVAL_OUT_DIR") or EVAL_DIR
EVAL_IDS = [q.strip() for q in os.environ.get("EVAL_IDS", "").split(",") if q.strip()]


# ===================================================================
# 3. COMPARAÇÃO DETERMINÍSTICA (EX estrito)
# ===================================================================
def _normalize_value(value):
    """Valor comparável: independe de tipo numérico, formato de data e caixa do texto."""
    if value is None:
        return None
    if hasattr(value, "iso_format"):
        return value.iso_format()[:10] if len(value.iso_format()) >= 10 else value.iso_format()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    if isinstance(value, str):
        text = value.strip().lower()
        try:
            return round(float(text.replace(",", ".")), 4) if re.fullmatch(r"-?\d+([.,]\d+)?", text) else text
        except ValueError:
            return text
    if isinstance(value, (list, tuple)):
        return tuple(sorted((_normalize_value(v) for v in value), key=repr))
    if isinstance(value, dict):
        return tuple(sorted((k, _normalize_value(v)) for k, v in value.items()))
    return str(value)


def _rows_signature(rows):
    """
    Conjunto de linhas comparável sem depender dos nomes das colunas.

    Cada linha vira o multiconjunto dos seus valores; colunas internas (_dataset_label) ficam de fora.
    """
    if not rows:
        return ()
    return tuple(sorted((_row_key(row) for row in rows), key=repr))


def _is_empty_or_zero_result(data):
    """Resultado vazio, ou uma linha só com zeros e nulos."""
    if not data:
        return True
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        values = [v for k, v in data[0].items() if not str(k).startswith("_")]
        if all(v is None or v == 0 or v == 0.0 for v in values):
            return True
    return False


def _row_key(row):
    if isinstance(row, dict):
        values = [_normalize_value(v) for k, v in row.items() if not str(k).startswith("_")]
    else:
        values = [_normalize_value(row)]
    return tuple(sorted(values, key=repr))


def _soft_f1(agent_rows, gold_rows):
    """
    Soft F1 por linha (adaptado do BIRD Mini-Dev): precisão e revocação das linhas do pipeline
    em relação às do gabarito. Dá crédito parcial quando falta ou sobra uma linha.
    """
    from collections import Counter
    agent, gold = Counter(_row_key(r) for r in agent_rows or []), Counter(_row_key(r) for r in gold_rows or [])
    if not agent and not gold:
        return 1.0
    common = sum((agent & gold).values())
    if not common:
        return 0.0
    precision, recall = common / sum(agent.values()), common / sum(gold.values())
    return round(2 * precision * recall / (precision + recall), 4)


# Contagem de chamadas a LLM e de tokens por questão (custo computacional)
_USAGE = {"calls": 0, "input": 0, "output": 0}
_USAGE_BY_MODEL: dict = {}  # acumulado da execução inteira: modelo -> chamadas e tokens
_USAGE_LOCK = threading.Lock()


def _install_usage_counter():
    from langchain_core.language_models.chat_models import BaseChatModel
    if getattr(BaseChatModel.generate, "_counted", False):
        return
    original = BaseChatModel.generate

    def counted(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        with _USAGE_LOCK:
            for generations in result.generations:
                for generation in generations:
                    _USAGE["calls"] += 1
                    usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                    _USAGE["input"] += usage.get("input_tokens", 0) or 0
                    _USAGE["output"] += usage.get("output_tokens", 0) or 0
                    name = getattr(self, "model", None) or getattr(self, "model_name", None) or type(self).__name__
                    acc = _USAGE_BY_MODEL.setdefault(str(name), {"calls": 0, "input": 0, "output": 0})
                    acc["calls"] += 1
                    acc["input"] += usage.get("input_tokens", 0) or 0
                    acc["output"] += usage.get("output_tokens", 0) or 0
        return result

    counted._counted = True
    BaseChatModel.generate = counted


def _reset_usage():
    with _USAGE_LOCK:
        _USAGE.update(calls=0, input=0, output=0)


def _anchored_share(gold_params, agent_param_sets):
    """
    Parte dos parâmetros do gabarito que o agente reproduziu com o mesmo valor (em %).

    A comparação é pelo valor, porque o nome do parâmetro pode variar (ex: periododia_periodo
    no agente e periododia_periodo_list no gabarito). Listas valem como conjunto.
    """
    if not gold_params:
        return ""
    agent_values = {_normalize_value(v) for params in agent_param_sets for v in (params or {}).values()}
    matched = sum(1 for v in gold_params.values() if _normalize_value(v) in agent_values)
    return round(100 * matched / len(gold_params), 1)


def _node_labels(cypher):
    """Rótulos de nó citados na consulta; tipos de relação ficam de fora."""
    return set(re.findall(r"\(\s*\w*\s*:\s*`?([A-Za-z0-9_]+)", cypher or ""))


# ===================================================================
# 4. JUIZ LLM (coluna própria, não entra no EX estrito)
# ===================================================================
JUDGE_ROWS = 30


def _llm_as_a_judge(question, gold_data, agent_data, gold_query, agent_query):
    from utils import clean_neo4j_values

    safe_gold_data = clean_neo4j_values(gold_data[:JUDGE_ROWS] if isinstance(gold_data, list) else gold_data)
    safe_agent_data = clean_neo4j_values(agent_data[:JUDGE_ROWS] if isinstance(agent_data, list) else agent_data)

    prompt = ChatPromptTemplate.from_template(
        "Você audita respostas de um sistema de consulta a um banco de grafos de sinistros de trânsito.\n"
        "Decida se os DADOS DO AGENTE trazem os mesmos fatos que os DADOS DO GABARITO para responder à pergunta.\n\n"
        "Não importam: nomes de colunas, ordem das linhas, formato dos números, nem o agente ter usado mais de uma consulta.\n"
        "Reprove se houver valor diferente, linha que falte ou sobre e que mude a resposta, ou filtro diferente do pedido.\n\n"
        "PERGUNTA: '{question}'\n\n"
        "GABARITO\nCONSULTA: {gold_query}\nDADOS ({gold_rows} linhas, até {limit} mostradas): {gold_data}\n\n"
        "AGENTE\nCONSULTAS: {agent_query}\nDADOS ({agent_rows} linhas, até {limit} mostradas): {agent_data}\n\n"
        "Responda apenas com JSON: {{\"aprovado\": true, \"motivo\": \"justificativa curta\"}}"
    )
    inputs = {
        "question": question,
        "gold_query": gold_query,
        "agent_query": agent_query,
        "gold_rows": len(gold_data or []),
        "agent_rows": len(agent_data or []),
        "limit": JUDGE_ROWS,
        "gold_data": json.dumps(safe_gold_data, ensure_ascii=False, default=str),
        "agent_data": json.dumps(safe_agent_data, ensure_ascii=False, default=str),
    }
    # Juiz de outra família de modelo (Groq); o gpt-5.4 do pipeline só entra se o juiz falhar.
    chain = (prompt | llm_judge | JsonOutputParser()).with_fallbacks([prompt | llm_full | JsonOutputParser()])
    try:
        result = chain.invoke(inputs)
        return bool(result.get("aprovado", False)), str(result.get("motivo", "Sem justificativa"))
    except Exception as e:
        return False, f"Falha na invocação do juiz: {e}"


# ===================================================================
# 5. EXECUÇÃO DE UMA QUESTÃO
# ===================================================================
def _run_agent(question, session_id):
    """Executa o pipeline e devolve os nós percorridos e a resposta final."""
    steps, answer = [], ""
    for event in executar_workflow(pergunta=question, session_id=session_id):
        if event.get("step") not in ("done", "error"):
            steps.append(event.get("step"))
        answer = event.get("final_answer", answer)
    return steps, answer


def _timed_query(cypher, params):
    start = time.time()
    result = execute_cypher_query(neo4j_driver, cypher, params)
    return result, time.time() - start


def _median_time(cypher, params, runs=3):
    times = sorted(_timed_query(cypher, params)[1] for _ in range(runs))
    return times[len(times) // 2]


def _block_learning():
    """A avaliação não pode aprender entre questões: exemplos, cache e padrões de erro ficam congelados."""
    from assets import DynamicExampleProvider
    import validators

    DynamicExampleProvider.add_success_example = lambda *a, **k: None
    semantic_cache.get = lambda *a, **k: None
    semantic_cache.add = lambda *a, **k: None
    validators.ErrorPatternDatabase.add_pattern = lambda *a, **k: None
    validators.ErrorPatternDatabase._save_patterns = lambda *a, **k: None
    validators.TrainingDataLogger.log_query_execution = lambda *a, **k: None


# ===================================================================
# 7. QUADRO-RESUMO PARA A TESE
# ===================================================================
CHART_REQUEST = re.compile(r"\b(gr[áa]fico|plot[ea]|plote|visualiz)", re.IGNORECASE)


def _br(value, decimals=1):
    """Número com vírgula decimal, para o texto da tese."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _wilson(successes, n, z=1.96):
    """Intervalo de confiança de Wilson (95%) para uma proporção, em %."""
    if not n:
        return None, None
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * max(0.0, center - half), 1), round(100 * min(1.0, center + half), 1)


def _rate_row(name, successes, n, note=""):
    low, high = _wilson(successes, n)
    return {"Métrica": name, "Valor": f"{_br(100 * successes / n)}%" if n else "-", "Contagem": f"{successes}/{n}",
            "IC 95% (Wilson)": f"{_br(low)}–{_br(high)}%" if n else "-", "Observação": note}


def _mean_row(name, series, unit="", note=""):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if not len(values):
        return {"Métrica": name, "Valor": "-", "Contagem": "0", "IC 95% (Wilson)": "-", "Observação": note}
    return {"Métrica": name, "Valor": f"{_br(values.mean(), 2)}{unit}", "Contagem": f"n={len(values)}",
            "IC 95% (Wilson)": "-", "Observação": f"mediana {_br(values.median(), 2)}{unit}" + (f"; {note}" if note else "")}


def build_summary(df):
    """Três quadros: métricas gerais, acerto por classe de pergunta e contagem por status."""
    n = len(df)
    charts = df[df["Gráfico Pedido"] == 1]
    topo = pd.to_numeric(df["Topo-Recall"], errors="coerce").fillna(0)
    faithful = pd.to_numeric(df["Fidelidade Numérica"], errors="coerce").dropna()
    general = pd.DataFrame([
        _rate_row("EX — acurácia de execução estrita (qualquer leitura válida)", int(df["EX-Acc"].sum()), n,
                  f"{int(df['EX-Acc'].sum() - df['EX Leitura Principal'].sum())} acerto(s) por leitura alternativa"),
        _rate_row("EX — leitura principal do gabarito", int(df["EX Leitura Principal"].sum()), n,
                  "comparável a gabarito de leitura única"),
        _rate_row("EX + aprovados pelo juiz LLM", int(df["EX+Juiz"].sum()), n, f"{int((df['Juiz'] == 1).sum())} aprovação(ões) do juiz"),
        _rate_row("Taxa de execução (Exec.)", int(df["Executável"].sum()), n, "consulta gerada e executada sem erro"),
        _mean_row("Soft F1 por linha", df["Soft F1"], note="só questões executadas"),
        _rate_row("EX na 1ª tentativa (sem autocorreção)", int(df["EX 1ª Tentativa"].sum()), n),
        _rate_row("Acertos obtidos por autocorreção", int(df["Acerto por Autocorreção"].sum()), n),
        _mean_row("VES (questões com EX=1 e consulta única)", df["VES"]),
        _mean_row("Recall de esquema (rótulos de nó)", df["Topo-Recall"], "%"),
        _rate_row("Recall de esquema estrito", int((topo >= 100).sum()), n, "todos os rótulos do gabarito selecionados"),
        _mean_row("Recall de valores (âncoras)", df["Âncoras (%)"], "%"),
        _rate_row("Fidelidade numérica da resposta", int(faithful.sum()), len(faithful), "todos os números do texto vêm dos dados"),
        _rate_row("Gráfico gerado (perguntas que pedem gráfico)", int(charts["Viz-Gen"].sum()), len(charts)),
        _mean_row("Latência E2E do pipeline", df["Latência E2E (s)"], " s"),
        _mean_row("Chamadas a LLM por questão", df["Chamadas LLM"]),
        _mean_row("Tokens por questão", df["Tokens"], note="entrada + saída, modelos via LangChain"),
        _mean_row("Autocorreções por questão", df["Retries"]),
        _mean_row("Nós do grafo percorridos", df["Passos Grafo"]),
    ])

    # Classes pela dificuldade fixada no gabarito (rubrica estrutural), não pela classificação do pipeline
    names = {"SIMPLE": "Simples", "MODERATE": "Moderada", "COMPLEX": "Complexa"}
    classified = df[df["Complexidade"].isin(list(names)) & df["Dificuldade"].isin(list(names.values()))]
    agree = int((classified["Complexidade"].map(names) == classified["Dificuldade"]).sum())
    general = pd.concat([general, pd.DataFrame([_rate_row(
        "Concordância do classificador de complexidade", agree, len(classified),
        "classe do pipeline igual à dificuldade do gabarito")])], ignore_index=True)

    groups = []
    levels = [(f"Dificuldade {d}", df[df["Dificuldade"] == d]) for d in names.values()]
    levels.append(("Sem dificuldade no gabarito", df[~df["Dificuldade"].isin(list(names.values()))]))
    for label, part in [("Todas", df)] + levels + \
                       [("Pedem gráfico", charts), ("Não pedem gráfico", df[df["Gráfico Pedido"] == 0])]:
        if not len(part):
            continue
        k = len(part)
        low, high = _wilson(int(part["EX-Acc"].sum()), k)
        groups.append({"Classe": label, "Questões": k,
                       "EX estrito": f"{_br(100 * part['EX-Acc'].mean())}% ({int(part['EX-Acc'].sum())}/{k})",
                       "IC 95%": f"{_br(low)}–{_br(high)}%",
                       "EX leitura principal": f"{_br(100 * part['EX Leitura Principal'].mean())}%",
                       "EX + juiz": f"{_br(100 * part['EX+Juiz'].mean())}%",
                       "Latência E2E média": f"{_br(pd.to_numeric(part['Latência E2E (s)'], errors='coerce').mean())} s"})
    by_class = pd.DataFrame(groups)

    kinds = df["Status"].astype(str).str.replace(r":.*$|\s*\(.*\)$", "", regex=True).str.strip()
    by_status = kinds.value_counts().rename_axis("Status").reset_index(name="Questões")
    by_status["%"] = [_br(100 * q / n) for q in by_status["Questões"]]
    return general, by_class, by_status


def _markdown(table):
    """Tabela Markdown sem depender de pacote extra."""
    columns = [str(c) for c in table.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def save_summary(df, folder, timestamp):
    general, by_class, by_status = build_summary(df)
    csv_path = os.path.join(folder, f"resumo_avaliacao_{timestamp}.csv")
    general.to_csv(csv_path, index=False, sep=";", encoding="utf-8-sig")
    md_path = os.path.join(folder, f"resumo_avaliacao_{timestamp}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Resumo da avaliação do pipeline ({timestamp})\n\n")
        f.write(f"Questões avaliadas: {len(df)}. Intervalos de confiança de Wilson a 95%.\n\n")
        f.write("## Métricas gerais\n\n" + _markdown(general) + "\n\n")
        f.write("## Acerto por classe de pergunta\n\n"
                "A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; "
                "a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.\n\n"
                + _markdown(by_class) + "\n\n")
        f.write("## Resultado por status\n\n" + _markdown(by_status) + "\n")
    return general, by_class, by_status, csv_path, md_path


# ===================================================================
# 6. AVALIAÇÃO PRINCIPAL
# ===================================================================
def run_sota_evaluation():
    os.makedirs(OUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(OUT_DIR, f"terminal_trace_{timestamp}.log")

    tee = LoggerTee(log_filename)
    sys.stdout = tee
    sys.stderr = tee

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.stream = sys.stdout

    print("\n🚀 Avaliação do pipeline: EX estrito (comparação determinística) + juiz LLM em coluna separada\n")

    if not os.path.exists(GOLD_STANDARD_FILE):
        print(f"❌ Arquivo do gabarito não encontrado em {GOLD_STANDARD_FILE}")
        sys.exit(1)

    with open(GOLD_STANDARD_FILE, 'r', encoding='utf-8') as fs:
        dataset = json.load(fs)
    if EVAL_IDS:
        dataset = [item for item in dataset if item.get("id") in EVAL_IDS]
        print(f"Subconjunto: {len(dataset)} pergunta(s) ({', '.join(EVAL_IDS)})")

    _block_learning()
    _install_usage_counter()
    metrics_summary = []
    session_id_map: dict = {}
    executor = ThreadPoolExecutor(max_workers=1)

    try:
        for item in dataset:
            qid = item.get("id", "Q_UNK")
            question = item.get("question", "")
            gold_cypher = item.get("cypher", "")
            depends_on = item.get("depends_on")

            print(f"\n{'='*85}\n⏳ [{qid}] Avaliando: '{question}'\n{'='*85}")
            start_time = time.time()
            row_chart = 1 if CHART_REQUEST.search(question) else 0

            row = {
                "QID": qid, "Status": "❌ FALHA DESCONHECIDA", "EX-Acc": 0, "Juiz": "", "EX+Juiz": 0,
                "Executável": 0, "Soft F1": "", "Fidelidade Numérica": "", "Chamadas LLM": 0, "Tokens": 0,
                "VES": "", "EX 1ª Tentativa": 0, "Acerto por Autocorreção": 0, "Retries": 0, "Passos Grafo": 0,
                "Latência E2E (s)": 0.0, "Gold DB Latency (s)": 0.0, "Viz-Gen": 0, "Topo-Recall": 0.0,
                "Âncoras (%)": "", "Linhas Pipeline": 0, "Linhas Gabarito": 0,
                "Dificuldade": item.get("dificuldade", ""), "Complexidade": "", "Gráfico Pedido": row_chart,
                "Leitura do Gabarito": "", "EX Leitura Principal": 0, "Erro do Pipeline": "",
                "Motivo do Juiz": "", "Consulta do Pipeline": "", "Resposta": "",
            }

            try:
                if depends_on and depends_on in session_id_map:
                    session_id = session_id_map[depends_on]
                else:
                    session_id = f"EVAL_{qid}_{int(time.time())}"
                session_id_map[qid] = session_id

                # Gabarito: só com os parâmetros dele, nunca completado pelos valores do agente
                gold_params = item.get("gold_params", {}) or {}
                missing = sorted(set(re.findall(r"\$(\w+)", gold_cypher)) - set(gold_params))
                if missing:
                    raise ValueError(f"gabarito incompleto: faltam os parâmetros {missing}")
                db_gabarito, gold_time = _timed_query(gold_cypher, gold_params)
                if db_gabarito.get("error"):
                    raise ValueError(f"a consulta do gabarito falhou: {db_gabarito['error']}")
                gabarito_data = db_gabarito.get("response", [])
                row["Gold DB Latency (s)"] = round(gold_time, 3)

                # Pergunta ambígua: o gabarito guarda uma consulta por leitura válida e o acerto vale para
                # qualquer uma (AMBROSIA, Saparina e Lapata, 2024). A primeira é a leitura principal.
                readings = [{"interpretacao": item.get("interpretacao", "principal"), "cypher": gold_cypher,
                             "params": gold_params, "data": gabarito_data}]
                for alt in item.get("interpretacoes_alternativas") or []:
                    alt_params = alt.get("gold_params", gold_params) or {}
                    alt_db, _ = _timed_query(alt["cypher"], alt_params)
                    if alt_db.get("error"):
                        raise ValueError(f"a leitura alternativa do gabarito falhou: {alt_db['error']}")
                    readings.append({"interpretacao": alt.get("interpretacao", "alternativa"), "cypher": alt["cypher"],
                                     "params": alt_params, "data": alt_db.get("response", [])})

                # Pipeline, com tempo máximo
                # Latência E2E: só o pipeline, da pergunta à resposta (sem gabarito, juiz nem medição do VES)
                _reset_usage()
                agent_start = time.time()
                future = executor.submit(_run_agent, question, session_id)
                try:
                    steps, answer = future.result(timeout=QUESTION_TIMEOUT)
                    row["Latência E2E (s)"] = round(time.time() - agent_start, 2)
                    with _USAGE_LOCK:
                        row["Chamadas LLM"], row["Tokens"] = _USAGE["calls"], _USAGE["input"] + _USAGE["output"]
                except FutureTimeout:
                    row["Latência E2E (s)"] = float(QUESTION_TIMEOUT)
                    row["Status"] = f"⏱️ TEMPO ESGOTADO ({QUESTION_TIMEOUT}s)"
                    print(f"   -> {row['Status']}")
                    # A execução presa segue numa thread; as próximas questões usam outro executor.
                    executor = ThreadPoolExecutor(max_workers=1)
                    continue

                final_state = app_langgraph.get_state({"configurable": {"thread_id": session_id}}).values
                agent_query = final_state.get("query") or ""
                agent_params = final_state.get("params") or {}
                agent_error = final_state.get("error")
                decomposed = bool((final_state.get("decomposition_plan") or {}).get("is_decomposed"))
                agent_data = final_state.get("results") or []

                row.update({
                    "Passos Grafo": len(steps),
                    "Retries": sum(1 for s in steps if s in ("error_diagnoser", "plan_refiner")),
                    "Linhas Pipeline": len(agent_data),
                    "Linhas Gabarito": len(gabarito_data),
                    "Erro do Pipeline": str(agent_error or ""),
                    "Consulta do Pipeline": agent_query[:2000],
                    "Resposta": " ".join(str(answer).split())[:1000],
                })
                # Em pergunta decomposta, os parâmetros ficam espalhados pelas sub-perguntas
                param_sets = [agent_params, final_state.get("global_params") or {}]
                param_sets += [r.get("params_used") or {} for r in final_state.get("sub_query_results") or []]
                row["Âncoras (%)"] = _anchored_share(gold_params, param_sets)
                row["Complexidade"] = (final_state.get("complexity_classification") or {}).get("complexity", "")

                viz_result = final_state.get("visualization_result") or {}
                row["Viz-Gen"] = 1 if (viz_result.get("status") == "success" and "html" in str(viz_result.get("output_file", ""))) else 0

                gold_labels = _node_labels(gold_cypher)
                agent_labels = {n.get("label") for n in (final_state.get("filtered_schema_json") or {}).get("nodes", [])}
                row["Topo-Recall"] = round(100 * len(gold_labels & agent_labels) / len(gold_labels), 1) if gold_labels else 100.0

                # EX estrito: mesmos valores, sem depender de nomes de coluna; zero só vale se o agente executou sem erro
                agent_ran = bool(agent_query) and not agent_error
                signature = _rows_signature(agent_data)
                matched = next((r for r in readings if agent_data and signature == _rows_signature(r["data"])), None)
                if agent_ran and not matched and len(readings) > 1:
                    # Sem acerto exato, juiz e Soft F1 usam a leitura mais próxima do que o agente entendeu.
                    closest = max(readings, key=lambda r: _soft_f1(agent_data, r["data"]))
                    gold_cypher, gold_params, gabarito_data = closest["cypher"], closest["params"], closest["data"]
                if matched:
                    gold_cypher, gold_params, gabarito_data = matched["cypher"], matched["params"], matched["data"]
                    if agent_ran:
                        row["Leitura do Gabarito"] = matched["interpretacao"]
                if agent_ran and matched:
                    row["EX-Acc"], row["Status"] = 1, "✅ MATCH EXATO"
                elif agent_ran and _is_empty_or_zero_result(gabarito_data) and _is_empty_or_zero_result(agent_data):
                    row["EX-Acc"], row["Status"] = 1, "✅ MATCH EXATO (zero)"
                elif not agent_ran:
                    row["Status"] = "❌ PIPELINE SEM CONSULTA VÁLIDA" if not agent_error else f"❌ ERRO DO PIPELINE: {str(agent_error)[:80]}"
                else:
                    approved, reason = _llm_as_a_judge(question, gabarito_data, agent_data, gold_cypher, agent_query)
                    row["Juiz"], row["Motivo do Juiz"] = int(approved), reason
                    row["Status"] = "⚖️ APROVADO PELO JUIZ" if approved else "❌ DIVERGÊNCIA"
                    print(f"   [Juiz]: {reason}")

                # EX pela leitura principal: comparável a um gabarito de leitura única
                row["EX Leitura Principal"] = 1 if row["EX-Acc"] and (matched is None or matched is readings[0]) else 0
                row["EX+Juiz"] = 1 if (row["EX-Acc"] or row["Juiz"] == 1) else 0
                row["EX 1ª Tentativa"] = 1 if (row["Retries"] == 0 and row["EX-Acc"]) else 0
                row["Acerto por Autocorreção"] = 1 if (row["Retries"] > 0 and row["EX-Acc"]) else 0

                # Taxa de execução (Exec.), Soft F1 por linha e fidelidade numérica da resposta em texto
                row["Executável"] = int(agent_ran)
                if agent_ran:
                    row["Soft F1"] = _soft_f1(agent_data, gabarito_data)
                    from utils import ungrounded_numbers
                    sources = [agent_data, final_state.get("global_params") or {}, agent_params, question]
                    sources += [r.get("results") or [] for r in final_state.get("sub_query_results") or []]
                    row["Fidelidade Numérica"] = 0 if ungrounded_numbers(str(answer), *sources) else 1

                # VES (BIRD): raiz da razão entre o tempo da consulta do gabarito e o da consulta do agente,
                # as duas medidas nas mesmas condições (banco já aquecido, mediana de 3 execuções)
                if row["EX-Acc"] and agent_query and not decomposed:
                    gold_warm = _median_time(gold_cypher, gold_params)
                    agent_warm = _median_time(agent_query, agent_params)
                    row["VES"] = round(math.sqrt(gold_warm / max(agent_warm, 1e-3)), 3)

            except Exception as e:
                row["Status"] = f"💥 CRASH: {str(e)[:100]}"
                print(f"   [CRÍTICO] Falha: {e}")

            finally:
                metrics_summary.append(row)
                print(f"   -> {row['Status']} | Passos: {row['Passos Grafo']} | Autocuras: {row['Retries']} | "
                      f"Latência E2E: {row['Latência E2E (s)']:.2f}s | Recall Topo: {row['Topo-Recall']:.1f}% | "
                      f"Âncoras: {row['Âncoras (%)']}% | Avaliação: {time.time() - start_time:.1f}s")

        # 7. RESUMO E EXPORTAÇÃO
        df = pd.DataFrame(metrics_summary)
        print("\n" + "="*85 + "\n📊 QUADRO RESUMO\n" + "="*85)
        print(df.drop(columns=["Consulta do Pipeline", "Resposta", "Motivo do Juiz", "Erro do Pipeline"]).to_string(index=False))
        general, by_class, by_status, summary_csv, summary_md = save_summary(df, OUT_DIR, timestamp)
        print("\n📋 MÉTRICAS GERAIS\n" + general.to_string(index=False))
        print("\n📋 ACERTO POR CLASSE\n" + by_class.to_string(index=False))
        print("\n📋 RESULTADO POR STATUS\n" + by_status.to_string(index=False))

        print(f"\n🏆 EX estrito: {df['EX-Acc'].mean() * 100:.1f}%")
        print(f"⚖️ EX + aprovados pelo juiz: {df['EX+Juiz'].mean() * 100:.1f}% "
              f"({int((df['Juiz'] == 1).sum())} aprovação(ões) do juiz)")
        print(f"⚡ EX na 1ª tentativa: {df['EX 1ª Tentativa'].mean() * 100:.1f}%")
        print(f"🩹 Acertos obtidos por autocorreção: {int(df['Acerto por Autocorreção'].sum())}")
        print(f"▶️ Taxa de execução: {df['Executável'].mean() * 100:.1f}%")
        ves = pd.to_numeric(df["VES"], errors="coerce").dropna()
        if len(ves):
            print(f"🚀 VES médio (questões com EX=1, consulta única): {ves.mean():.3f}")
        print(f"⏱️ Latência E2E média do pipeline: {df['Latência E2E (s)'].mean():.2f}s")
        print(f"🕸️ Recall topológico médio: {df['Topo-Recall'].mean():.1f}%")
        anchors = pd.to_numeric(df["Âncoras (%)"], errors="coerce").dropna()
        if len(anchors):
            print(f"⚓ Âncoras corretas (parâmetros do gabarito reproduzidos): {anchors.mean():.1f}%")

        with open(os.path.join(OUT_DIR, f"tokens_por_modelo_{timestamp}.json"), "w", encoding="utf-8") as fu:
            json.dump(_USAGE_BY_MODEL, fu, ensure_ascii=False, indent=2)
        print(f"Tokens por modelo: {json.dumps(_USAGE_BY_MODEL, ensure_ascii=False)}")
        out_file = os.path.join(OUT_DIR, f"avaliacao_pipeline_{timestamp}.csv")
        df.to_csv(out_file, index=False, sep=";", encoding="utf-8-sig")
        print(f"\n💾 Por questão: {out_file}")
        print(f"💾 Quadro-resumo: {summary_md} (e {os.path.basename(summary_csv)})")

    finally:
        executor.shutdown(wait=False)
        try:
            neo4j_driver.close()
        except Exception:
            pass
        if isinstance(sys.stdout, LoggerTee):
            sys.stdout.close()
            sys.stdout, sys.stderr = sys.stdout.terminal_out, sys.stderr.terminal_err


if __name__ == "__main__":
    run_sota_evaluation()
