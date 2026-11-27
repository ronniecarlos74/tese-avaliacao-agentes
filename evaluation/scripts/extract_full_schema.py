from neo4j import GraphDatabase
import os

# ==========================================
# 1. CONFIGURAÇÕES DE CONEXÃO
# ==========================================
NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USER = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]

# ==========================================
# 2. MAPEAMENTO COMPLETO DA ONTOLOGIA (Exaustivo)
# ==========================================
QUERIES = {
    # --- DIMENSÃO: SINISTRO E CAUSAS ---
    "Classificação do Acidente": "MATCH (s:Sinistro) WHERE s.classificacao_acidente IS NOT NULL RETURN DISTINCT s.classificacao_acidente AS valor",
    "Tipo de Acidente": "MATCH (s:Sinistro) WHERE s.tipo_acidente IS NOT NULL RETURN DISTINCT s.tipo_acidente AS valor",
    "Causa Principal": "MATCH (c:CausaPrincipal) RETURN DISTINCT c.descricao AS valor",
    "Causa Concorrente": "MATCH (c:CausaConcorrente) RETURN DISTINCT c.descricao AS valor",
    "Fator (Contribuinte)": "MATCH (f:Fator) RETURN DISTINCT f.nome AS valor",
    "Evento (Dinâmica - Descrição)": "MATCH (e:Evento) RETURN DISTINCT e.descricao AS valor",
    "Evento (Dinâmica - Ação)": "MATCH (e:Evento) WHERE e.acao IS NOT NULL RETURN DISTINCT e.acao AS valor",
    "Evento (Dinâmica - Origem)": "MATCH (e:Evento) WHERE e.origem IS NOT NULL RETURN DISTINCT e.origem AS valor",
    
    # --- DIMENSÃO: DANOS E APOIO ---
    "Dano Patrimonial": "MATCH (d:DanoPatrimonial) RETURN DISTINCT d.descricao AS valor",
    "Dano Ambiental": "MATCH (d:DanoAmbiental) RETURN DISTINCT d.descricao AS valor",
    "Apoio de Outros Órgãos": "MATCH (a:ApoioOutrosOrgaos) RETURN DISTINCT a.tipo_orgao AS valor",
    
    # --- DIMENSÃO: TEMPO E CLIMA ---
    "Fase do Dia": "MATCH (n:FaseDia) RETURN DISTINCT n.fase AS valor",
    "Período do Dia": "MATCH (n:PeriodoDia) RETURN DISTINCT n.periodo AS valor",
    "Condição Meteorológica": "MATCH (n:CondicaoClimatica) RETURN DISTINCT n.tipo AS valor",
    
    # --- DIMENSÃO: LOCALIZAÇÃO E VIA ---
    "UF": "MATCH (n:UF) RETURN DISTINCT n.sigla AS valor",
    "Município": "MATCH (n:Municipio) RETURN DISTINCT n.nome AS valor",
    "Rodovia (Número)": "MATCH (n:Rodovia) RETURN DISTINCT n.numero AS valor",
    "Rodovia (Tipo)": "MATCH (n:Rodovia) WHERE n.tipo IS NOT NULL RETURN DISTINCT n.tipo AS valor",
    "Condição da Pista": "MATCH (n:CondicaoPista) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Pista": "MATCH (n:TipoPista) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Via": "MATCH (n:TipoVia) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Pavimento": "MATCH (n:TipoPavimento) RETURN DISTINCT n.tipo AS valor",
    "Sentido da Via": "MATCH (n:SentidoVia) RETURN DISTINCT n.sentido AS valor",
    "Zona (Urbana/Rural)": "MATCH (n:Zona) RETURN DISTINCT n.tipo AS valor",
    "Urbanização (Localização)": "MATCH (l:Localizacao) WHERE l.urbanizacao IS NOT NULL RETURN DISTINCT l.urbanizacao AS valor",
    "Estrutura da Via (Traçado)": "MATCH (n:EstruturaVia) RETURN DISTINCT n.tipo AS valor",
    "Acostamento": "MATCH (n:Acostamento) RETURN DISTINCT n.tipo AS valor",
    "Canteiro Central": "MATCH (n:CanteiroCentral) RETURN DISTINCT toString(n.presente) AS valor",
    "Iluminação Artificial": "MATCH (n:IluminacaoArtificial) RETURN DISTINCT toString(n.presente) AS valor",
    
    # --- DIMENSÃO: VEÍCULO ---
    "Fabricante do Veículo": "MATCH (n:Fabricante) RETURN DISTINCT n.nome AS valor",
    "Modelo do Veículo": "MATCH (n:Modelo) RETURN DISTINCT n.nome AS valor",
    "Espécie de Veículo": "MATCH (n:EspecieVeiculo) RETURN DISTINCT n.tipo AS valor",
    "Categoria de Veículo": "MATCH (n:CategoriaVeiculo) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Veículo": "MATCH (n:TipoVeiculo) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Tração": "MATCH (n:TipoTracao) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Carroceria": "MATCH (n:TipoCarroceria) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Carga (Label)": "MATCH (n:TipoCarga) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Carga (Propriedade)": "MATCH (v:Veiculo) WHERE v.tipo_carga IS NOT NULL RETURN DISTINCT v.tipo_carga AS valor",
    "Tipo de Monta (Dano Veicular)": "MATCH (n:TipoMonta) RETURN DISTINCT n.tipo AS valor",
    "Tipo de Placa": "MATCH (n:TipoPlaca) RETURN DISTINCT n.tipo AS valor",
    "Manobra": "MATCH (n:Manobra) RETURN DISTINCT n.tipo AS valor",
    "Cor do Veículo": "MATCH (v:Veiculo) WHERE v.cor IS NOT NULL RETURN DISTINCT v.cor AS valor",
    "País da Placa": "MATCH (v:Veiculo) WHERE v.pais_placa IS NOT NULL RETURN DISTINCT v.pais_placa AS valor",
    "Fabricante Pneus": "MATCH (v:Veiculo) WHERE v.fabricante_pneus IS NOT NULL RETURN DISTINCT v.fabricante_pneus AS valor",
    "Estrutura Veículo": "MATCH (v:Veiculo) WHERE v.estrutura_veiculo IS NOT NULL RETURN DISTINCT v.estrutura_veiculo AS valor",
    "Motivo Encaminhamento Veículo": "MATCH (v:Veiculo) WHERE v.motivo_encaminhamento_veiculo IS NOT NULL RETURN DISTINCT v.motivo_encaminhamento_veiculo AS valor",
    "Status de Encaminhamento": "MATCH (n:StatusEncaminhamento) RETURN DISTINCT n.status AS valor",
    
    # --- DIMENSÃO: PESSOA ---
    "Tipo de Envolvido": "MATCH (p:Pessoa) WHERE p.tipo_envolvido IS NOT NULL RETURN DISTINCT p.tipo_envolvido AS valor",
    "Estado Físico (Lesão)": "MATCH (p:Pessoa) WHERE p.estado_fisico IS NOT NULL RETURN DISTINCT p.estado_fisico AS valor",
    "Sexo": "MATCH (p:Pessoa) WHERE p.sexo IS NOT NULL RETURN DISTINCT p.sexo AS valor",
    "Estado Civil": "MATCH (p:Pessoa) WHERE p.estado_civil IS NOT NULL RETURN DISTINCT p.estado_civil AS valor",
    "Grau de Instrução": "MATCH (p:Pessoa) WHERE p.grau_instrucao IS NOT NULL RETURN DISTINCT p.grau_instrucao AS valor",
    "Uso de Cinto de Segurança": "MATCH (p:Pessoa) WHERE p.uso_cinto IS NOT NULL RETURN DISTINCT p.uso_cinto AS valor",
    "Uso de Capacete": "MATCH (p:Pessoa) WHERE p.uso_capacete IS NOT NULL RETURN DISTINCT p.uso_capacete AS valor",
    "Sinais de Embriaguez": "MATCH (p:Pessoa) WHERE p.sinais_embriaguez IS NOT NULL RETURN DISTINCT p.sinais_embriaguez AS valor",
    "Documento de Identificação": "MATCH (p:Pessoa) WHERE p.documento_identificacao IS NOT NULL RETURN DISTINCT p.documento_identificacao AS valor",
    "Categoria Habilitação": "MATCH (p:Pessoa) WHERE p.categoria_habilitacao IS NOT NULL RETURN DISTINCT p.categoria_habilitacao AS valor",
    "País Habilitação": "MATCH (p:Pessoa) WHERE p.pais_habilitacao IS NOT NULL RETURN DISTINCT p.pais_habilitacao AS valor",
    "Motivo Encaminhamento Envolvido": "MATCH (p:Pessoa) WHERE p.motivo_encaminhamento_envolvido IS NOT NULL RETURN DISTINCT p.motivo_encaminhamento_envolvido AS valor",
    "Dispositivo Retenção Criança": "MATCH (p:Pessoa) WHERE p.dispositivo_retenção_crianca IS NOT NULL RETURN DISTINCT p.dispositivo_retenção_crianca AS valor",
    
    # --- DIMENSÃO: VOLUMETRIA E SENSORES ---
    "Sentido da Via (Volumetria)": "MATCH (l:LeituraVolumetria) WHERE l.sentido IS NOT NULL RETURN DISTINCT l.sentido AS valor",
    "Faixa de Rolamento (Volumetria)": "MATCH (l:LeituraVolumetria) WHERE l.faixa IS NOT NULL RETURN DISTINCT l.faixa AS valor",
    "Faixa de Velocidade (Volumetria)": "MATCH (l:LeituraVolumetria) WHERE l.faixa_de_velocidade IS NOT NULL RETURN DISTINCT l.faixa_de_velocidade AS valor",
    "Tipo de Veículo Contado (Volumetria)": "MATCH (t:TipoVeiculoContado) RETURN DISTINCT t.tipo AS valor",
    "Concessionária (Operadora do Sensor)": "MATCH (c:Concessionaria) RETURN DISTINCT c.nome AS valor",
    "Operadora Inicial (Sensor)": "MATCH (s:Sensor) WHERE s.operadoraInicial IS NOT NULL RETURN DISTINCT s.operadoraInicial AS valor",
    "Tipo de Pista (Local Sensor)": "MATCH (ls:LocalSensor) WHERE ls.tipo_de_pista IS NOT NULL RETURN DISTINCT ls.tipo_de_pista AS valor"
}

OUTPUT_FILE = os.path.join("data", "evaluation", "agent2", "input", "ontologia_completa.txt")

def fetch_distinct(tx, query):
    result = tx.run(query)
    # Pega o valor, ignorando nulos, e converte para string (útil para booleanos como presente/ausente)
    return [str(record["valor"]) for record in result if record["valor"] is not None]

def main():
    print("🔌 Conectando ao Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("========================================================\n")
        f.write("DICIONÁRIO OFICIAL DA ONTOLOGIA DE STT (PRF) - COMPLETO\n")
        f.write("========================================================\n\n")
        
        with driver.session() as session:
            for categoria, query in QUERIES.items():
                print(f"🔍 Extraindo: {categoria}...")
                try:
                    valores = session.execute_read(fetch_distinct, query)
                    # Remove duplicatas e ordena alfabeticamente
                    valores = sorted(list(set(valores)))
                    
                    f.write(f"[{categoria}]\n")
                    if valores:
                        for val in valores: 
                            f.write(f"  - {val}\n")
                    else:
                        f.write("  - (Nenhum valor encontrado no banco)\n")
                    f.write("\n")
                except Exception as e:
                    f.write(f"[{categoria}]\n  - ERRO NA EXTRAÇÃO: {e}\n\n")
                    print(f"❌ Erro em {categoria}: {e}")
                    
    driver.close()
    print(f"\n✅ Dicionário exaustivo exportado com sucesso para: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()