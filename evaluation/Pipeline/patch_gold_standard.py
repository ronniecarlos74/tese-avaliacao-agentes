import json
import os
import sys

# ===================================================================
# 1. SOTA FIX: RESOLUÇÃO DINÂMICA DE CAMINHOS (MODULE NOT FOUND FIX)
# ===================================================================
# Garante que as pastas 'src' e a raiz do projeto sejam descobertas 
# independentemente do diretório a partir do qual você execute o comando.
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
src_path = os.path.join(project_root, "src")

if src_path not in sys.path:
    sys.path.append(src_path)
if project_root not in sys.path:
    sys.path.append(project_root)

# Agora as importações locais funcionarão perfeitamente
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from src.config import llm_full

# Mapeia os ficheiros dinamicamente na mesma pasta de onde o script roda
DATASET_PATH = os.path.join(current_dir, "gold_standard_complete.json")
OUTPUT_PATH = os.path.join(current_dir, "gold_standard_fixed.json")

def fix_dataset_offline():
    print("🚀 Iniciando Curadoria Offline SOTA (Injection de gold_params)...")
    print(f"📂 Lendo Ground Truth de: {DATASET_PATH}")
    
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERRO CRÍTICO: Arquivo de dataset não encontrado no caminho {DATASET_PATH}.")
        print("Certifique-se de que o arquivo 'gold_standard_complete_2.json' está na mesma pasta deste script.")
        return
        
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
        
    prompt = ChatPromptTemplate.from_template(
        "Você é um Engenheiro de Dados construindo um benchmark Text-to-Cypher SOTA.\n"
        "Extraia os valores exatos para as variáveis parametrizadas (com $) presentes na QUERY CYPHER baseando-se na PERGUNTA.\n\n"
        "**PERGUNTA:** {question}\n"
        "**CYPHER:** {cypher}\n\n"
        "**REGRAS DE TIPAGEM ESTRITA:**\n"
        "1. Retorne APENAS um JSON válido. As chaves devem ser o nome exato do parâmetro (omitindo o $).\n"
        "2. Coerção Numérica: Anos, quilometragens (km) e meses DEVEM ser formatados nativamente como `Integer` ou `Float` (ex: 2023, não \"2023\").\n"
        "3. Coerção de Arrays: Se o Cypher usar `IN $lista` ou `IN $array`, o valor DEVE obrigatoriamente ser mapeado como uma lista JSON `[\"valor1\", \"valor2\"]`.\n"
        "4. Se a query não utilizar parâmetros ($), retorne um objeto vazio {{}}.\n\n"
        "SAÍDA JSON:"
    )
    
    chain = prompt | llm_full | JsonOutputParser()
    fixed_dataset = []
    
    total = len(dataset)
    for idx, item in enumerate(dataset):
        qid = item.get("id", f"Q{idx}")
        question = item.get("question", "")
        cypher = item.get("cypher", "")
        
        print(f"🔄 Processando [{idx+1}/{total}] {qid}: {question[:60]}...")
        
        # Fast-path: Ignora invocação de LLM se não houver $ na query
        if "$" not in cypher:
            item["gold_params"] = {}
        else:
            try:
                params = chain.invoke({"question": question, "cypher": cypher})
                item["gold_params"] = params
            except Exception as e:
                print(f"  ❌ Erro de parsing do LLM para a query {qid}: {e}")
                item["gold_params"] = {}
                
        fixed_dataset.append(item)
        
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as out:
        json.dump(fixed_dataset, out, ensure_ascii=False, indent=2)
        
    print(f"\n✅ Operação de Curadoria concluída com sucesso.")
    print(f"💾 Novo dataset imutável exportado em: {OUTPUT_PATH}")
    print("⚠️  Substitua o caminho do GOLD_STANDARD_FILE no seu 'evaluate_pipeline_2.py' para apontar para este novo arquivo 'gold_standard_fixed.json'.")

if __name__ == "__main__":
    fix_dataset_offline()