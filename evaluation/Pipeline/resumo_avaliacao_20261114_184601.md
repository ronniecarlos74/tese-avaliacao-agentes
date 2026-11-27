# Resumo da avaliação do pipeline (20261114_184601)

Questões avaliadas: 100. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita (qualquer leitura válida) | 83,0% | 83/100 | 74,5–89,1% | 3 acerto(s) por leitura alternativa |
| EX — leitura principal do gabarito | 80,0% | 80/100 | 71,1–86,7% | comparável a gabarito de leitura única |
| EX + aprovados pelo juiz LLM | 89,0% | 89/100 | 81,4–93,7% | 6 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 98,0% | 98/100 | 93,0–99,4% | consulta gerada e executada sem erro |
| Soft F1 por linha | 0,87 | n=98 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 80,0% | 80/100 | 71,1–86,7% |  |
| Acertos obtidos por autocorreção | 3,0% | 3/100 | 1,0–8,5% |  |
| VES (questões com EX=1 e consulta única) | 0,94 | n=80 | - | mediana 1,00 |
| Recall de esquema (rótulos de nó) | 97,46% | n=100 | - | mediana 100,00% |
| Recall de esquema estrito | 92,0% | 92/100 | 85,0–95,9% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 95,20% | n=90 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 100,0% | 98/98 | 96,2–100,0% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 75,0% | 3/4 | 30,1–95,4% |  |
| Latência E2E do pipeline | 26,50 s | n=100 | - | mediana 22,20 s |
| Chamadas a LLM por questão | 11,22 | n=100 | - | mediana 10,00 |
| Tokens por questão | 43200,33 | n=100 | - | mediana 33736,50; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 0,20 | n=100 | - | mediana 0,00 |
| Nós do grafo percorridos | 21,02 | n=100 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 92,0% | 92/100 | 85,0–95,9% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX leitura principal | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|---|
| Todas | 100 | 83,0% (83/100) | 74,5–89,1% | 80,0% | 89,0% | 26,5 s |
| Dificuldade Simples | 34 | 94,1% (32/34) | 80,9–98,4% | 94,1% | 94,1% | 21,0 s |
| Dificuldade Moderada | 33 | 97,0% (32/33) | 84,7–99,5% | 93,9% | 97,0% | 22,8 s |
| Dificuldade Complexa | 33 | 57,6% (19/33) | 40,8–72,8% | 51,5% | 75,8% | 35,9 s |
| Pedem gráfico | 4 | 100,0% (4/4) | 51,0–100,0% | 100,0% | 100,0% | 30,2 s |
| Não pedem gráfico | 96 | 82,3% (79/96) | 73,5–88,6% | 79,2% | 88,5% | 26,3 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 83 | 83,0 |
| ❌ DIVERGÊNCIA | 9 | 9,0 |
| ⚖️ APROVADO PELO JUIZ | 6 | 6,0 |
| ❌ ERRO DO PIPELINE | 2 | 2,0 |
