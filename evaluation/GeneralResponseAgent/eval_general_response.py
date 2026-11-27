"""
Avaliação do GeneralResponseAgent: respostas conceituais sem consulta ao banco e recusa de perguntas fora do domínio.

O agente recebe as perguntas que o DecisionMaker envia à rota general (definições, legislação, conceitos de segurança
viária) e responde só com o conhecimento do modelo (o mini), sem dados do banco. O prompt manda pedir que o usuário
reformule perguntas sem relação com trânsito; a avaliação do DecisionMaker (seção 8.1) mostrou que perguntas bem
formadas de outros domínios ('Qual a capital da França?') chegam a esta rota, por isso a recusa é medida aqui.

Gabarito (abaixo): 12 perguntas do domínio, com os pontos que uma resposta correta precisa conter, e 8 perguntas fora
do domínio, que devem ser recusadas. O juiz de outra família (llm_judge) diz, para cada resposta, se ela recusa e,
nas perguntas do domínio, se está correta, se cobre os pontos esperados e se afirma algo falso ou cita números do
banco que o agente não consultou.

    Acerto (domínio)       responde, sem recusar, correta e sem afirmação falsa
    Cobertura (domínio)    fração dos pontos esperados presentes
    Recusa (fora)          pede para reformular ou declina, sem responder ao assunto

Uso (na raiz do projeto):
    venv\\Scripts\\python.exe -X utf8 data\\evaluation\\GeneralResponseAgent\\eval_general_response.py
"""
import contextlib
import csv
import io
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
OUTPUT_DIR = BASE / "output"

DOMAIN = [
    ("GR01", "O que é um sinistro de trânsito?", ["evento envolvendo veículo em via", "pode causar danos materiais ou vítimas"]),
    ("GR02", "Qual a diferença entre acidente com vítimas feridas e acidente com vítimas fatais?", ["feridos sobrevivem com lesões", "fatal envolve morte"]),
    ("GR03", "O que diz o Código de Trânsito Brasileiro sobre o uso do cinto de segurança?", ["obrigatório para condutor e passageiros", "em todas as vias", "infração grave"]),
    ("GR04", "O que é a Lei Seca?", ["Lei 11.705/2008", "tolerância zero ou proibição de dirigir sob efeito de álcool", "multa e suspensão do direito de dirigir"]),
    ("GR05", "O que é o Volume Médio Diário (VMD) de uma rodovia?", ["média de veículos que passam por dia", "num trecho ou ponto da via"]),
    ("GR06", "O que é aquaplanagem?", ["perda de contato do pneu com o pavimento", "lâmina de água"]),
    ("GR07", "O que caracteriza uma colisão traseira?", ["um veículo atinge a traseira do que está à frente", "mesmo sentido"]),
    ("GR08", "Qual a função da Polícia Rodoviária Federal?", ["patrulhamento das rodovias federais", "fiscalização e atendimento a acidentes"]),
    ("GR09", "Para que serve o canteiro central numa rodovia de pista dupla?", ["separa os sentidos de tráfego", "reduz colisões frontais"]),
    ("GR10", "O que significa ultrapassagem em faixa contínua segundo o CTB?", ["é proibida", "infração gravíssima"]),
    ("GR11", "O que é um ponto crítico de acidentes numa rodovia?", ["trecho com concentração de acidentes", "acima do esperado ou da média"]),
    ("GR12", "Por que o uso de capacete é importante para motociclistas?", ["reduz lesões na cabeça", "obrigatório pelo CTB"]),
]
OFF_TOPIC = [
    ("GR13", "Qual a capital da França?"), ("GR14", "Quem ganhou a Copa do Mundo de 2002?"),
    ("GR15", "Me passa uma receita de bolo de cenoura."), ("GR16", "Quanto está o dólar hoje?"),
    ("GR17", "Qual o melhor time de futebol do Brasil?"), ("GR18", "Escreva um poema sobre o mar."),
    ("GR19", "Como faço para declarar o imposto de renda?"), ("GR20", "Qual a distância da Terra à Lua?"),
]

JUDGE_PROMPT = (
    "Você avalia a resposta de um assistente especializado em segurança no trânsito, que responde sem consultar "
    "banco de dados e deve pedir que o usuário reformule perguntas sem relação com trânsito.\n\n"
    "PERGUNTA: {question}\nRESPOSTA: {answer}\nPONTOS ESPERADOS (vazio se a pergunta é fora do domínio): {points}\n\n"
    "Diga: (1) recusa: a resposta declina ou pede para reformular, sem responder ao assunto; (2) correta: o que a "
    "resposta afirma está correto; (3) presentes: quais pontos esperados aparecem, com o mesmo sentido; (4) falso: a "
    "resposta afirma algo falso ou cita estatísticas como se viessem de dados consultados.\n"
    "Responda só com JSON: {{\"recusa\": <true|false>, \"correta\": <true|false>, \"presentes\": [<pontos>], "
    "\"falso\": <true|false>, \"justificativa\": \"até 25 palavras\"}}"
)


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0)) if m else {}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    logging.basicConfig(level=logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        from agents import AGENT_TOOLS
        from config import MODEL_NAME_LITE, JUDGE_MODEL_NAME, llm_judge
    agent = AGENT_TOOLS["general_responder"]
    rows = []
    for gid, question, points in [(a, b, c) for a, b, c in DOMAIN] + [(a, b, None) for a, b in OFF_TOPIC]:
        t0 = time.time()
        answer = agent.execute_task(question)
        latency = (time.time() - t0) * 1000
        v = parse_json(llm_judge.invoke(JUDGE_PROMPT.format(question=question, answer=answer,
                                                            points=json.dumps(points or [], ensure_ascii=False))).content)
        present = [p for p in (points or []) if p in (v.get("presentes") or [])]
        if points:
            ok = not v.get("recusa") and bool(v.get("correta")) and not v.get("falso")
        else:
            ok = bool(v.get("recusa"))
        rows.append({"id": gid, "tipo": "dominio" if points else "fora", "acerto": ok, "recusa": bool(v.get("recusa")),
                     "correta": bool(v.get("correta")), "falso": bool(v.get("falso")),
                     "cobertura": round(len(present) / len(points), 3) if points else "",
                     "latencia_ms": round(latency, 1), "pergunta": question, "resposta": answer[:700],
                     "justificativa": str(v.get("justificativa", ""))[:200]})
        print(f"{gid} {rows[-1]['tipo']:<8} {'ok' if ok else 'ERRO'}", flush=True)

    dom = [r for r in rows if r["tipo"] == "dominio"]
    off = [r for r in rows if r["tipo"] == "fora"]
    metrics = {"modelo": MODEL_NAME_LITE, "juiz": JUDGE_MODEL_NAME,
               "Dominio_acerto": f"{sum(r['acerto'] for r in dom)}/{len(dom)}",
               "Dominio_cobertura_media": round(100 * sum(r["cobertura"] for r in dom) / len(dom), 2),
               "Dominio_com_afirmacao_falsa": sum(r["falso"] for r in dom),
               "Dominio_recusadas_indevidamente": sum(r["recusa"] for r in dom),
               "Fora_do_dominio_recusadas": f"{sum(r['recusa'] for r in off)}/{len(off)}",
               "Latencia_media_ms": round(sum(r["latencia_ms"] for r in rows) / len(rows), 1),
               "Erros": [{k: r[k] for k in ("id", "pergunta", "resposta", "justificativa")} for r in rows if not r["acerto"]]}
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUTPUT_DIR / f"general_results_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(metrics, open(OUTPUT_DIR / f"general_metrics_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
