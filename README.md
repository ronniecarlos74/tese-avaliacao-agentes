# Avaliação dos agentes – material suplementar da tese

Material suplementar da tese de doutorado **"Um modelo voltado à análise de sinistros de trânsito em rodovias federais por meio de representação do conhecimento e modelos de linguagem"**, de Ronnie Carlos Tavares Nunes (PPGEGC/UFSC, 2026). O orientador é o Prof. Alexandre Leopoldo Gonçalves, Dr.

Este repositório reúne os conjuntos de referência (gabaritos), os scripts de avaliação, as rodadas e os registros de execução do Capítulo 8 da tese. O código dos agentes, os prompts e a base de dados da PRF **não** estão aqui.

## Estrutura

Cada pasta de `evaluation/` corresponde a um agente ou a uma etapa avaliada. Em geral, os gabaritos ficam na raiz da pasta ou em `input/`. As rodadas ficam em `output/`, nomeadas pela data e hora da execução (`AAAAMMDD_HHMMSS`). A rodada citada na tese costuma ser a mais recente de cada pasta.

| Seção da tese | Agente | Pasta |
|---|---|---|
| 8.1 | DecisionLLMAgent (orquestrador semântico) | `1-DecisonMaker/` |
| 8.2 | CoreferenceResolutionAgent | `2-Coreference/` |
| 8.3 | HistoryCheckAgent | `3-HistoryChecker/` |
| 8.4 | SchemaLinkingAgent | `4-SchemaLinker/` |
| 8.5 | SemanticPlannerAgent | `5-SemanticPlanner/` |
| 8.6 | QueryComplexityClassifierAgent | `7-ComplexityClassifier/` |
| 8.7 | EntityRefinementAgent | `6-EntityRefiner/` |
| 8.8 | GraphExplorationAgent | `GraphExplorer/` |
| 8.9 | QueryDecompositionAgent | `DecompositonAgent/` |
| 8.10 | PlanRefinementAgent | `8-PlanRefinement/` |
| 8.11 | GenerativeQueryAgent | `GenerativeQueryAgent/` |
| 8.12 | QueryPlanRanker | `QueryPlanRanker/` |
| 8.13 | CypherLint | `CypherLint/` |
| 8.14 | SanityCheck | `SanityCheck/` |
| 8.15 | AnalysisAgent | `AnalysisAgent/` |
| 8.16 | QueryValidatorAgent | `QueryValidatorAgent/` |
| 8.17 | FactCheckerAgent | `FactCheckerAgent/` |
| 8.18 | TemporalExtractor | `TemporalExtractor/` |
| 8.19 | VisualizationAgent | `VisualizationAgent/` |
| 8.20 | Agentes de apoio | `ConfidenceScorer/`, `ErrorClassification/`, `GeneralResponseAgent/`, `LocalComputeEngine/` |
| 8.21 | Avaliação de ponta a ponta do pipeline | `Pipeline/` |
| – | Diagnóstico do planejador estrutural nas subconsultas de volume (complementa a 8.21) | `QueryPlanner/` |

A pasta `scripts/` reúne os scripts de avaliação dos agentes das seções 8.1 a 8.8 e o extrator do esquema do grafo. Os demais scripts ficam na pasta de cada agente.

Exemplo, Seção 8.2: o gabarito de 118 perguntas está em `2-Coreference/input/coreference_gold_standard.csv` (separador `;`). São 79 perguntas dependentes do histórico e 39 independentes. Cada linha traz o resumo do turno anterior, os parâmetros acumulados, a pergunta, o rótulo esperado e os termos esperados e proibidos na reescrita. A rodada final está em `2-Coreference/output/coreference_metrics_20261114_172833.json` e `coreference_results_20261114_172833.csv`.

Exceção, Seção 8.15: o conjunto de 105 cenários do AnalysisAgent não fica na pasta dele. O script `AnalysisAgent/eval_analysis_agent.py` junta as 100 perguntas de `QueryPlanRanker/gold_standard_query_ranker.json` e as cinco consultas com resposta zero da lista `LEGIT_ZERO` de `SanityCheck/build_gold_sanity.py`; o arquivo `AnalysisAgent/gold_standard_antigo_jul2026.json` é da avaliação de julho de 2026, com resultados simulados, e não é o usado na tese.

## O que foi retirado ou alterado em relação ao repositório de trabalho

- **Código dos agentes e prompts:** ficam no repositório privado do artefato. Os scripts de avaliação importam módulos de `src/`, que não está aqui. Por isso, servem para documentar o método, mas não rodam isoladamente.
- **Base da PRF:** nenhum dado bruto da PRF foi incluído. Saiu o arquivo `7-ComplexityClassifier/input/ontologia_completa.txt`, uma extração dos valores do grafo que continha trechos das narrativas originais.
- **Identificadores:** nos resultados de consulta, envolvidos e protocolos aparecem pseudonimizados (`pessoa_0001`, `protocolo_0001`), como no grafo usado na avaliação. As descrições de eventos que aparecem em alguns resultados ("v1 trafegava pela faixa 1…") são fragmentos da sequência de eventos extraída das narrativas, sem identificação de pessoas.
- **Credenciais:** `scripts/extract_full_schema.py` lê o endereço e a senha do Neo4j das variáveis de ambiente `NEO4J_URI`, `NEO4J_USERNAME` e `NEO4J_PASSWORD`.
- **Caminhos locais:** os caminhos da máquina do autor foram substituídos por `<PROJETO>` (raiz do projeto) e `<HOME>` (pasta do usuário).
- **Cache:** arquivos `__pycache__` e `.pyc` foram removidos.

## Modelos

As rodadas registram o modelo usado em cada agente (por exemplo, `gpt-5.4-mini`) e, quando há, o modelo juiz (por exemplo, `qwen/qwen3.8-27b`). Os nomes estão nos arquivos `*_metrics_*.json` e nos registros de execução.

## Licença

A definir pelo autor. Sugestão para dados e resultados: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Como citar

NUNES, R. C. T. **Um modelo voltado à análise de sinistros de trânsito em rodovias federais por meio de representação do conhecimento e modelos de linguagem**: material suplementar de avaliação. 2026. Disponível em: <ENDEREÇO DO REPOSITÓRIO OU DOI>.
