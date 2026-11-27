"""
Gera data/dicionario/schema_descriptions.json: uma descrição curta de cada par (nó, propriedade),
escrita por LLM a partir do nome e de amostras reais do banco, com as formas como um usuário se
refere àquele dado (expansão de documento, no espírito do doc2query; Nogueira et al., 2019).

O gerador não vê o gabarito da avaliação. O arquivo é um artefato fixo: é gerado uma vez e versionado.

Uso (na raiz do projeto): venv\\Scripts\\python.exe data\\evaluation\\GraphExplorer\\build_schema_descriptions.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "dicionario" / "schema_descriptions.json"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from langchain_openai import ChatOpenAI
    from neo4j import GraphDatabase

    schema = json.load(open(ROOT / "data" / "dicionario" / "nl2cypher_schema.json", encoding="utf-8"))
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]), encrypted=False)
    items = []
    with driver.session(database=os.environ.get("NEO4J_DATABASE", "neo4j")) as session:
        for node in schema["nodes"]:
            for prop in node["properties"]:
                if prop.get("projection_hint") == "exclude":
                    continue
                label, name = node["label"], prop["name"]
                record = session.run(f"MATCH (n:`{label}`) WHERE n.`{name}` IS NOT NULL "
                                     f"RETURN collect(DISTINCT toString(n.`{name}`))[..8] AS s").single()
                items.append({"par": f"{label}.{name}", "amostras": [str(v)[:60] for v in record["s"]]})
    driver.close()

    llm = ChatOpenAI(model=os.environ.get("MODEL_NAME_LITE", "gpt-5.4-mini"))
    prompt = (
        "Você documenta o esquema de um banco de grafos de acidentes de trânsito em rodovias federais "
        "(boletins da PRF) e de contagem volumétrica de tráfego por sensores.\n"
        "Para cada par Nó.propriedade abaixo, com amostras reais, escreva em português uma descrição de "
        "até 30 palavras: o que o dado representa e as palavras que um usuário usaria para se referir a ele "
        "(sinônimos, conceitos derivados, como 'idade' para data de nascimento ou 'ano' e 'mês' para uma data).\n"
        "Responda apenas com um objeto JSON {\"Nó.propriedade\": \"descrição\"} com todos os pares.\n\n"
    )
    descriptions = {}
    for start in range(0, len(items), 45):
        batch = items[start:start + 45]
        reply = llm.invoke(prompt + json.dumps(batch, ensure_ascii=False)).content
        reply = reply[reply.find("{"):reply.rfind("}") + 1]
        descriptions.update(json.loads(reply))
    missing = [i["par"] for i in items if i["par"] not in descriptions]
    OUT.write_text(json.dumps(dict(sorted(descriptions.items())), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(descriptions)} descrições gravadas em {OUT}; faltando: {missing}")


if __name__ == "__main__":
    main()
