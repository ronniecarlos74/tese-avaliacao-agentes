import json
import os

# Determina caminhos absolutos baseados na localização do script
script_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_dir, "cypher_lint_gold_standard.json")

print("=======================================================================")
# 1. Base Real com 10 Casos de Teste Iniciais 100% aderentes ao Schema
print("🎯 Estruturando os 10 casos base com nós e propriedades reais...")
# ===================================================================
gold_standard = [
    {
        "id": 1,
        "query": "MATCH (s:Sinistro {tipo_sinistro: $tipo}) RETURN COUNT(DISTINCT s) AS total",
        "expected_valid": True,
        "description": "Query perfeitamente otimizada com filtros inline e contagem distinta protegida."
    },
    {
        "id": 2,
        "query": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao) MATCH (s)-[:ENVOLVE]->(v:Veiculo) WHERE l.br = $br RETURN COUNT(s) AS total",
        "expected_valid": False,
        "description": "CRÍTICO (HIGH): Uso de COUNT(s) sem DISTINCT em múltiplos MATCHs. Alto risco de Fan-out."
    },
    {
        "id": 3,
        "query": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao)-[:LOCALIZADA_EM]->(m:Municipio) WHERE m.nome = $municipio RETURN s.tipo_sinistro AS tipo, COUNT(DISTINCT s) AS total ORDER BY total DESC",
        "expected_valid": True,
        "description": "AVISO (MEDIUM): Possui cláusula ORDER BY mas omite o LIMIT. Alerta de performance, mas a query é semanticamente aceita."
    },
    {
        "id": 4,
        "query": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao)-[:LOCALIZADA_EM]->(m:Municipio {nome: $municipio}) RETURN m.nome, COLLECT(s.tipo_sinistro) AS tipos",
        "expected_valid": True,
        "description": "AVISO (MEDIUM): Uso de COLLECT() sem DISTINCT. Pode gerar duplicatas na lista, mas a query continua válida."
    },
    {
        "id": 5,
        "query": "MATCH (s:Sinistro) MATCH (m:Municipio) WHERE s.numero_protocolo = m.nome RETURN COUNT(DISTINCT s)",
        "expected_valid": True,
        "description": "ALERTA (LOW): Junção implícita por múltiplos blocos MATCH isolados. Gera aviso de produto cartesiano implícito."
    },
    {
        "id": 6,
        "query": "MATCH (s:Sinistro) WHERE s.classificacao_acidente = $classe RETURN COUNT(DISTINCT s)",
        "expected_valid": True,
        "description": "ALERTA (LOW): Filtro WHERE simples aplicado logo após o MATCH. O ideal para indexação seria inline: (s:Sinistro {prop: val})."
    },
    {
        "id": 7,
        "query": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao) OPTIONAL MATCH (s)-[:ENVOLVE]->(v:Veiculo) WHERE v.tipo_veiculo = $tipo RETURN s, v",
        "expected_valid": True,
        "description": "ALERTA (LOW): OPTIONAL MATCH seguido de cláusula WHERE restritiva externa. Poderia ser um MATCH normal."
    },
    {
        "id": 8,
        "query": "MATCH (l:Localizacao)-[:LOCALIZADA_EM]->(m:Municipio {nome: $municipio})<-[:LOCALIZADA_EM]-(l2:Localizacao)<-[:OCORREU_EM]-(s:Sinistro)-[:ENVOLVE]->(v:Veiculo) RETURN COUNT(v) AS total_veiculos",
        "expected_valid": False,
        "description": "CRÍTICO (HIGH): Multiplicação combinatorial ao tentar contar nós de ponta (Veículos) usando COUNT cruzado sem DISTINCT."
    },
    {
        "id": 9,
        "query": "MATCH (p:Pessoa)-[:CONDUZ]->(v:Veiculo)<-[:ENVOLVE]-(s:Sinistro)-[:OCORREU_EM]->(l:Localizacao)-[:LOCALIZADA_EM]->(m:Municipio {nome: $municipio}) RETURN p.estado_fisico, COUNT(DISTINCT s) AS total_acidentes LIMIT 50",
        "expected_valid": True,
        "description": "Query de produção multi-hop complexa, porém totalmente blindada com DISTINCT e LIMIT adequados."
    },
    {
        "id": 10,
        "query": "MATCH (s:Sinistro)-[:OCORREU_EM]->(l:Localizacao) MATCH (l)-[:LOCALIZADA_EM]->(m:Municipio) MATCH (m)-[:PERTENCE_A]->(u:UF {sigla: $uf}) RETURN COUNT(m)",
        "expected_valid": False,
        "description": "CRÍTICO (HIGH): Múltiplos saltos topológicos para agrupamento regional sem proteção de cardinalidade única no COUNT."
    }
]

# Dados reais extraídos cirurgicamente do seu nl2cypher_schema.json
entidades_validas = [
    {"label": "Sinistro", "prop": "tipo_sinistro", "param": "$tipo"},
    {"label": "Veiculo", "prop": "tipo_veiculo", "param": "$veiculo"},
    {"label": "Pessoa", "prop": "estado_fisico", "param": "$estado"},
    {"label": "Localizacao", "prop": "br", "param": "$br"},
    {"label": "CausaPrincipal", "prop": "descricao", "param": "$causa"},
    {"label": "CondicaoClimatica", "prop": "tipo", "param": "$clima"},
    {"label": "LeituraVolumetria", "prop": "faixa_de_velocidade", "param": "$velocidade"},
    {"label": "Municipio", "prop": "nome", "param": "$cidade"}
]

current_id = 11

# ===================================================================
# 2. Geração da Família HIGH ERRORS (expected_valid: False) -> 30 Itens
# Padrões que ativam as travas de Fan-Out e Cartesian Product Críticos
# ===================================================================
print("🧩 Injetando 30 cenários de erros críticos (HIGH: Fan-out e Produtos Cartesianos)...")
for i in range(30):
    e1 = entidades_validas[i % len(entidades_validas)]
    e2 = entidades_validas[(i + 1) % len(entidades_validas)]
    
    if i % 2 == 0:
        # Padrão Fan-Out Crítico: Múltiplos MATCHs com contagem vulnerável (sem DISTINCT)
        query = f"MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo) MATCH (s)-[:OCORREU_EM]->(l:Localizacao) WHERE v.{e1['prop']} = {e1['param']} RETURN COUNT(s) AS erro_{current_id}"
    else:
        # Padrão Produto Cartesiano Crítico: Blocos MATCH totalmente desconectados entre si
        query = f"MATCH (s:{e1['label']}) MATCH (lv:{e2['label']}) WHERE s.{e1['prop']} = {e1['param']} RETURN COUNT(s)"
        
    gold_standard.append({
        "id": current_id,
        "query": query,
        "expected_valid": False,
        "description": f"Estresse Crítico #{current_id}: Violação de integridade física/topológica do grafo."
    })
    current_id += 1

# ===================================================================
# 3. Geração da Família MEDIUM WARNINGS (expected_valid: True) -> 30 Itens
# Padrões sintáticos válidos, mas que geram punições de score por falta de LIMIT ou COLLECT sadios
# ===================================================================
print("📊 Injetando 30 cenários de alertas de performance média (MEDIUM: Missing Limit/Collect)...")
for i in range(30):
    e = entidades_validas[i % len(entidades_validas)]
    
    if i % 2 == 0:
        # ORDER BY sem LIMIT correspondente ao final da projeção
        query = f"MATCH (x:{e['label']}) WHERE x.{e['prop']} = {e['param']} RETURN x.{e['prop']}, COUNT(DISTINCT x) AS qtd ORDER BY tirar_limite_{current_id} DESC"
    else:
        # COLLECT sem a proteção do operador DISTINCT interno
        query = f"MATCH (s:Sinistro)-[:ENVOLVE]->(v:Veiculo) WHERE v.{e['prop']} = {e['param']} RETURN s.numero_protocolo, COLLECT(v.tipo_veiculo) AS lista_{current_id}"
        
    gold_standard.append({
        "id": current_id,
        "query": query,
        "expected_valid": True,
        "description": f"Alerta de Performance #{current_id}: Sobrecarga de memória RAM e agrupamentos redundantes."
    })
    current_id += 1

# ===================================================================
# 4. Geração da Família LOW/CLEAN QUERIES (expected_valid: True) -> 30 Itens
# Padrões com alertas leves de indexação (WHERE) ou queries perfeitamente otimizadas de produção
# ===================================================================
print("✨ Injetando 30 cenários de queries leves com avisos de índice ou código 100% limpo...")
for i in range(30):
    e = entidades_validas[i % len(entidades_validas)]
    
    if i % 2 == 0:
        # Filtro WHERE ineficiente posicionado fora do casamento do padrão inline
        query = f"MATCH (n:{e['label']}) WHERE n.{e['prop']} = {e['param']} RETURN COUNT(DISTINCT n)"
    else:
        # Query Padrão Ouro: Filtros embutidos no nó (Inline), contagem distinta e teto de segurança ativo
        query = f"MATCH (s:Sinistro {{tipo_sinistro: $tipo}})-[:OCORREU_EM]->(l:Localizacao {{br: $br}}) RETURN s.numero_protocolo, COUNT(DISTINCT s) LIMIT 20"
        
    gold_standard.append({
        "id": current_id,
        "query": query,
        "expected_valid": True,
        "description": f"Padrão Ouro/Aviso Leve #{current_id}: Código aderente aos índices de busca do Neo4j."
    })
    current_id += 1

# ===================================================================
# 5. Escrita Física e Salvamento Consolidados
# ===================================================================
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(gold_standard, f, indent=2, ensure_ascii=False)

print("\n=======================================================================")
print(f"✅ SUCESSO: O gabarito real '{json_path}' foi construído!")
print(f"🚀 Total de Casos Prontos para o Teste de Estresse: {len(gold_standard)} itens.")
print("=======================================================================")