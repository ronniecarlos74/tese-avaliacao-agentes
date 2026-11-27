# Resumo da avaliação do pipeline (20261107_191842)

Questões avaliadas: 100. Intervalos de confiança de Wilson a 95%.

## Métricas gerais

| Métrica | Valor | Contagem | IC 95% (Wilson) | Observação |
|---|---|---|---|---|
| EX — acurácia de execução estrita | 72,0% | 72/100 | 62,5–79,9% |  |
| EX + aprovados pelo juiz LLM | 75,0% | 75/100 | 65,7–82,5% | 3 aprovação(ões) do juiz |
| Taxa de execução (Exec.) | 99,0% | 99/100 | 94,6–99,8% | consulta gerada e executada sem erro |
| Soft F1 por linha | 0,75 | n=99 | - | mediana 1,00; só questões executadas |
| EX na 1ª tentativa (sem autocorreção) | 72,0% | 72/100 | 62,5–79,9% |  |
| Acertos obtidos por autocorreção | 0,0% | 0/100 | 0,0–3,7% |  |
| VES (questões com EX=1 e consulta única) | 1,00 | n=70 | - | mediana 1,01 |
| Recall de esquema (rótulos de nó) | 97,12% | n=100 | - | mediana 100,00% |
| Recall de esquema estrito | 90,0% | 90/100 | 82,6–94,5% | todos os rótulos do gabarito selecionados |
| Recall de valores (âncoras) | 92,88% | n=91 | - | mediana 100,00% |
| Fidelidade numérica da resposta | 100,0% | 98/98 | 96,2–100,0% | todos os números do texto vêm dos dados |
| Gráfico gerado (perguntas que pedem gráfico) | 100,0% | 4/4 | 51,0–100,0% |  |
| Latência E2E do pipeline | 24,57 s | n=100 | - | mediana 19,12 s |
| Chamadas a LLM por questão | 13,84 | n=100 | - | mediana 12,00 |
| Tokens por questão | 50697,15 | n=100 | - | mediana 44762,50; entrada + saída, modelos via LangChain |
| Autocorreções por questão | 0,16 | n=100 | - | mediana 0,00 |
| Nós do grafo percorridos | 21,19 | n=100 | - | mediana 18,00 |
| Concordância do classificador de complexidade | 85,0% | 85/100 | 76,7–90,7% | classe do pipeline igual à dificuldade do gabarito |

## Acerto por classe de pergunta

A dificuldade é a fixada no gabarito por rubrica estrutural da consulta Cypher; a classificação feita pelo próprio pipeline fica na coluna Complexidade do CSV detalhado.

| Classe | Questões | EX estrito | IC 95% | EX + juiz | Latência E2E média |
|---|---|---|---|---|---|
| Todas | 100 | 72,0% (72/100) | 62,5–79,9% | 75,0% | 24,6 s |
| Dificuldade Simples | 34 | 97,1% (33/34) | 85,1–99,5% | 97,1% | 19,1 s |
| Dificuldade Moderada | 33 | 84,8% (28/33) | 69,1–93,3% | 84,8% | 19,3 s |
| Dificuldade Complexa | 33 | 33,3% (11/33) | 19,8–50,4% | 42,4% | 35,5 s |
| Pedem gráfico | 4 | 75,0% (3/4) | 30,1–95,4% | 75,0% | 23,9 s |
| Não pedem gráfico | 96 | 71,9% (69/96) | 62,2–79,9% | 75,0% | 24,6 s |

## Resultado por status

| Status | Questões | % |
|---|---|---|
| ✅ MATCH EXATO | 71 | 71,0 |
| ❌ DIVERGÊNCIA | 24 | 24,0 |
| ⚖️ APROVADO PELO JUIZ | 3 | 3,0 |
| ❌ ERRO DO PIPELINE | 1 | 1,0 |
| 💥 CRASH | 1 | 1,0 |
