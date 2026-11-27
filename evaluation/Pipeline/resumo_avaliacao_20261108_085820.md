# Resumo da avaliação do pipeline (20261108_085820)

Questões avaliadas: 100. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita (qualquer leitura válida) | 83,0% | 83/100 | 74,5–89,1% | 1 acerto(s) por leitura alternativa |
| EX — leitura principal do gabarito | 82,0% | 82/100 | 73,3–88,3% | comparável a gabarito de leitura única |
| EX + aprovados pelo juiz LLM | 85,0% | 85/100 | 76,7–90,7% | 2 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 99,0% | 99/100 | 94,6–99,8% | consulta gerada e executada sem erro |
| Soft F1 por linha | 0,88 | n=99 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 80,0% | 80/100 | 71,1–86,7% |  |
| Acertos obtidos por autocorreção | 3,0% | 3/100 | 1,0–8,5% |  |
| VES (questões com EX=1 e consulta única) | 1,05 | n=78 | - | mediana 1,00 |
| Recall de esquema (rótulos de nó) | 97,55% | n=100 | - | mediana 100,00% |
| Recall de esquema estrito | 94,0% | 94/100 | 87,5–97,2% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 93,35% | n=90 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 100,0% | 99/99 | 96,3–100,0% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 100,0% | 4/4 | 51,0–100,0% |  |
| Latência E2E do pipeline | 21,57 s | n=100 | - | mediana 17,13 s |
| Chamadas a LLM por questão | 11,38 | n=100 | - | mediana 10,00 |
| Tokens por questão | 39601,18 | n=100 | - | mediana 32164,00; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 0,10 | n=100 | - | mediana 0,00 |
| Nós do grafo percorridos | 20,66 | n=100 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 85,0% | 85/100 | 76,7–90,7% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX leitura principal | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|---|
| Todas | 100 | 83,0% (83/100) | 74,5–89,1% | 82,0% | 85,0% | 21,6 s |
| Dificuldade Simples | 34 | 85,3% (29/34) | 69,9–93,6% | 85,3% | 85,3% | 17,2 s |
| Dificuldade Moderada | 33 | 93,9% (31/33) | 80,4–98,3% | 90,9% | 93,9% | 19,4 s |
| Dificuldade Complexa | 33 | 69,7% (23/33) | 52,7–82,6% | 69,7% | 75,8% | 28,2 s |
| Pedem gráfico | 4 | 100,0% (4/4) | 51,0–100,0% | 100,0% | 100,0% | 23,1 s |
| Não pedem gráfico | 96 | 82,3% (79/96) | 73,5–88,6% | 81,2% | 84,4% | 21,5 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 83 | 83,0 |
| ❌ DIVERGÊNCIA | 14 | 14,0 |
| ⚖️ APROVADO PELO JUIZ | 2 | 2,0 |
| ❌ ERRO DO PIPELINE | 1 | 1,0 |
