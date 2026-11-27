# Resumo da avaliação do pipeline (20261117_092003)

Questões avaliadas: 100. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita (qualquer leitura válida) | 85,0% | 85/100 | 76,7–90,7% | 2 acerto(s) por leitura alternativa |
| EX — leitura principal do gabarito | 83,0% | 83/100 | 74,5–89,1% | comparável a gabarito de leitura única |
| EX + aprovados pelo juiz LLM | 89,0% | 89/100 | 81,4–93,7% | 4 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 97,0% | 97/100 | 91,5–99,0% | consulta gerada e executada sem erro |
| Soft F1 por linha | 0,89 | n=97 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 82,0% | 82/100 | 73,3–88,3% |  |
| Acertos obtidos por autocorreção | 3,0% | 3/100 | 1,0–8,5% |  |
| VES (questões com EX=1 e consulta única) | 0,93 | n=80 | - | mediana 0,96 |
| Recall de esquema (rótulos de nó) | 98,55% | n=100 | - | mediana 100,00% |
| Recall de esquema estrito | 96,0% | 96/100 | 90,2–98,4% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 93,72% | n=90 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 99,0% | 96/97 | 94,4–99,8% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 100,0% | 4/4 | 51,0–100,0% |  |
| Latência E2E do pipeline | 37,87 s | n=100 | - | mediana 33,64 s |
| Chamadas a LLM por questão | 10,76 | n=100 | - | mediana 10,00 |
| Tokens por questão | 71666,30 | n=100 | - | mediana 58705,50; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 0,12 | n=100 | - | mediana 0,00 |
| Nós do grafo percorridos | 20,48 | n=100 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 91,0% | 91/100 | 83,8–95,2% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX leitura principal | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|---|
| Todas | 100 | 85,0% (85/100) | 76,7–90,7% | 83,0% | 89,0% | 37,9 s |
| Dificuldade Simples | 34 | 94,1% (32/34) | 80,9–98,4% | 94,1% | 94,1% | 27,1 s |
| Dificuldade Moderada | 33 | 97,0% (32/33) | 84,7–99,5% | 90,9% | 97,0% | 34,1 s |
| Dificuldade Complexa | 33 | 63,6% (21/33) | 46,6–77,8% | 63,6% | 75,8% | 52,7 s |
| Pedem gráfico | 4 | 100,0% (4/4) | 51,0–100,0% | 100,0% | 100,0% | 39,3 s |
| Não pedem gráfico | 96 | 84,4% (81/96) | 75,8–90,3% | 82,3% | 88,5% | 37,8 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 85 | 85,0 |
| ❌ DIVERGÊNCIA | 8 | 8,0 |
| ⚖️ APROVADO PELO JUIZ | 4 | 4,0 |
| ❌ ERRO DO PIPELINE | 3 | 3,0 |
