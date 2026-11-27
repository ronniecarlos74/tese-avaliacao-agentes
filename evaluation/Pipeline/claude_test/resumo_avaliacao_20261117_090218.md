# Resumo da avaliação do pipeline (20261117_090218)

Questões avaliadas: 3. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita (qualquer leitura válida) | 66,7% | 2/3 | 20,8–93,9% | 0 acerto(s) por leitura alternativa |
| EX — leitura principal do gabarito | 66,7% | 2/3 | 20,8–93,9% | comparável a gabarito de leitura única |
| EX + aprovados pelo juiz LLM | 66,7% | 2/3 | 20,8–93,9% | 0 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 66,7% | 2/3 | 20,8–93,9% | consulta gerada e executada sem erro |
| Soft F1 por linha | 1,00 | n=2 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 66,7% | 2/3 | 20,8–93,9% |  |
| Acertos obtidos por autocorreção | 0,0% | 0/3 | 0,0–56,2% |  |
| VES (questões com EX=1 e consulta única) | 0,78 | n=2 | - | mediana 0,78 |
| Recall de esquema (rótulos de nó) | 100,00% | n=3 | - | mediana 100,00% |
| Recall de esquema estrito | 100,0% | 3/3 | 43,8–100,0% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 100,00% | n=3 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 100,0% | 2/2 | 34,2–100,0% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 0,0% | 0/1 | 0,0–79,3% |  |
| Latência E2E do pipeline | 53,01 s | n=3 | - | mediana 40,16 s |
| Chamadas a LLM por questão | 11,67 | n=3 | - | mediana 11,00 |
| Tokens por questão | 76741,67 | n=3 | - | mediana 54265,00; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 1,00 | n=3 | - | mediana 0,00 |
| Nós do grafo percorridos | 20,00 | n=3 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 33,3% | 1/3 | 6,1–79,2% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX leitura principal | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|---|
| Todas | 3 | 66,7% (2/3) | 20,8–93,9% | 66,7% | 66,7% | 53,0 s |
| Dificuldade Simples | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 33,7 s |
| Dificuldade Moderada | 1 | 0,0% (0/1) | 0,0–79,3% | 0,0% | 0,0% | 85,1 s |
| Dificuldade Complexa | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 40,2 s |
| Pedem gráfico | 1 | 0,0% (0/1) | 0,0–79,3% | 0,0% | 0,0% | 85,1 s |
| Não pedem gráfico | 2 | 100,0% (2/2) | 34,2–100,0% | 100,0% | 100,0% | 36,9 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 2 | 66,7 |
| ❌ ERRO DO PIPELINE | 1 | 33,3 |
