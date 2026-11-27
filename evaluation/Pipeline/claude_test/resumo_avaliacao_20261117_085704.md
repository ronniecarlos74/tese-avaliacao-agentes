# Resumo da avaliação do pipeline (20261117_085704)

Questões avaliadas: 3. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita (qualquer leitura válida) | 100,0% | 3/3 | 43,8–100,0% | 0 acerto(s) por leitura alternativa |
| EX — leitura principal do gabarito | 100,0% | 3/3 | 43,8–100,0% | comparável a gabarito de leitura única |
| EX + aprovados pelo juiz LLM | 100,0% | 3/3 | 43,8–100,0% | 0 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 100,0% | 3/3 | 43,8–100,0% | consulta gerada e executada sem erro |
| Soft F1 por linha | 1,00 | n=3 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 100,0% | 3/3 | 43,8–100,0% |  |
| Acertos obtidos por autocorreção | 0,0% | 0/3 | 0,0–56,2% |  |
| VES (questões com EX=1 e consulta única) | 0,97 | n=3 | - | mediana 0,99 |
| Recall de esquema (rótulos de nó) | 100,00% | n=3 | - | mediana 100,00% |
| Recall de esquema estrito | 100,0% | 3/3 | 43,8–100,0% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 100,00% | n=3 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 100,0% | 3/3 | 43,8–100,0% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 100,0% | 1/1 | 20,7–100,0% |  |
| Latência E2E do pipeline | 47,39 s | n=3 | - | mediana 47,08 s |
| Chamadas a LLM por questão | 10,33 | n=3 | - | mediana 11,00 |
| Tokens por questão | 53783,33 | n=3 | - | mediana 53031,00; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 0,00 | n=3 | - | mediana 0,00 |
| Nós do grafo percorridos | 18,00 | n=3 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 33,3% | 1/3 | 6,1–79,2% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX leitura principal | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|---|
| Todas | 3 | 100,0% (3/3) | 43,8–100,0% | 100,0% | 100,0% | 47,4 s |
| Dificuldade Simples | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 60,4 s |
| Dificuldade Moderada | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 47,1 s |
| Dificuldade Complexa | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 34,7 s |
| Pedem gráfico | 1 | 100,0% (1/1) | 20,7–100,0% | 100,0% | 100,0% | 47,1 s |
| Não pedem gráfico | 2 | 100,0% (2/2) | 34,2–100,0% | 100,0% | 100,0% | 47,5 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 3 | 100,0 |
