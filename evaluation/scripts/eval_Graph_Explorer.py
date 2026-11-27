# ===================================================================
# SCRIPT DE AVALIAÇÃO COGNITIVA MULTIDIMENSIONAL SOTA (evaluate_explorer.py)
# CAMADA DE RECUPERAÇÃO - GRAPH EXPLORATION AGENT
# ===================================================================

import json
import re
import math
import time
import random
import logging
import os
from typing import List, Dict, Any, Tuple

# Importação dos componentes reais do ecossistema do projeto
try:
    from src.agents import AGENT_TOOLS, GraphExplorationAgent
except ImportError:
    from agents import AGENT_TOOLS, GraphExplorationAgent

# Configuração de logs para capturar o comportamento do Probing
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class SemanticPerturbationEngine:
    """
    Mecanismo de Perturbação Estocástica Adversarial (SOTA 2026).
    Simula variações caóticas de digitação humana para testar a resiliência OOD do agente.
    """
    @staticmethod
    def apply_noise(text: str) -> str:
        r = random.random()
        if r < 0.15:
            return text.upper()
        elif r < 0.30:
            return text[:-1] if len(text) > 4 else text
        elif r < 0.45:
            return text.replace(" ", "  ")
        return text


class GraphExplorationEvaluator:
    """
    Engine de Finalidade Científica para Medição Multidimensional do Agente.
    """
    def __init__(self, agent: GraphExplorationAgent, schema: Dict[str, Any]):
        self.agent = agent
        self.schema = schema
        
    def calculate_ndcg(self, ranking: List[Tuple[str, str]], expected_node: str, expected_prop: str, k: int = 3) -> float:
        dcg = 0.0
        for idx, (label, prop) in enumerate(ranking[:k]):
            if str(label).strip().lower() == str(expected_node).strip().lower() and str(prop).strip().lower() == str(expected_prop).strip().lower():
                rel = 1.0
            elif str(label).strip().lower() == str(expected_node).strip().lower():
                rel = 0.5
            else:
                rel = 0.0
            dcg += (2**rel - 1) / math.log2(idx + 2)
        idcg = (2**1.0 - 1) / math.log2(0 + 2) 
        return dcg / idcg if idcg > 0 else 0.0

    def run_evaluation(self, gold_standard: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_cases = len(gold_standard)
        hits_at_1_pure = 0
        hits_at_1_perturbed = 0
        
        sum_reciprocal_rank = 0.0
        sum_ndcg = 0.0
        sum_context_recall = 0.0
        sum_context_relevance = 0.0
        
        total_latency = 0.0
        total_tokens = 0
        count_perturbed_runs = 0
        count_pure_runs = 0
        
        print(f"\n🚀 A iniciar framework de avaliação SOTA: {total_cases} casos de teste únicos.")
        print("=" * 85)

        for idx, case in enumerate(gold_standard, 1):
            concept_pure = case["concept"]
            expected_node = case["expected_node"]
            expected_prop = case["expected_prop"]
            
            concept_perturbed = SemanticPerturbationEngine.apply_noise(concept_pure)
            is_perturbed = (concept_pure != concept_perturbed)
            
            if is_perturbed:
                count_perturbed_runs += 1
            else:
                count_pure_runs += 1
            
            start_time = time.perf_counter()
            try:
                agent_output = self.agent.resolve_concept(concept_perturbed, self.schema)
                
                # ─── ✅ PARSER RESILIENTE SOTA (Trata String Combinada Node.Property ou Dicionários) ───
                generated_node = None
                generated_prop = None
                
                if isinstance(agent_output, str):
                    if "." in agent_output:
                        generated_node, generated_prop = agent_output.split(".", 1)
                    else:
                        generated_prop = agent_output
                elif isinstance(agent_output, dict):
                    prop_candidate = agent_output.get("result") or agent_output.get("property") or agent_output.get("target_prop") or agent_output.get("generated_prop")
                    node_candidate = agent_output.get("target_node") or agent_output.get("node") or agent_output.get("node_label") or agent_output.get("target_label")
                    
                    if isinstance(prop_candidate, str) and "." in prop_candidate:
                        generated_node, generated_prop = prop_candidate.split(".", 1)
                    else:
                        generated_prop = prop_candidate
                        generated_node = node_candidate
                        
                    # Fallback secundário: Varre valores do dicionário atrás de notação com ponto
                    if not generated_prop:
                        for k, v in agent_output.items():
                            if isinstance(v, str) and "." in v:
                                generated_node, generated_prop = v.split(".", 1)
                                break
                
                metadata = agent_output.get("metadata", {}) if isinstance(agent_output, dict) else {}
                tokens_run = metadata.get("total_tokens", 0) if isinstance(metadata, dict) else 0
                total_tokens += tokens_run if isinstance(tokens_run, (int, float)) else 0
                
            except Exception as e:
                logging.error(f"Falha crítica no caso {idx}: {e}")
                generated_prop, generated_node = None, None
            
            end_time = time.perf_counter()
            total_latency += (end_time - start_time)

            str_node_gen = str(generated_node).strip().lower() if generated_node else ""
            str_prop_gen = str(generated_prop).strip().lower() if generated_prop else ""
            str_node_exp = str(expected_node).strip().lower()
            str_prop_exp = str(expected_prop).strip().lower()

            if str_node_gen == str_node_exp and str_prop_gen == str_prop_exp:
                if is_perturbed: hits_at_1_perturbed += 1
                else: hits_at_1_pure += 1
                status = "✅ HIT"
            else:
                status = "❌ MISS"

            candidates = self.agent._get_schema_candidates(concept_perturbed, self.schema)
            
            is_in_candidates = any(
                str(c[0]).strip().lower() == str_node_exp and str(c[1]).strip().lower() == str_prop_exp 
                for c in candidates if isinstance(c, (list, tuple)) and len(c) >= 2
            )
            sum_context_recall += 1.0 if is_in_candidates else 0.0
            
            useful_candidates = sum(
                1 for c in candidates if isinstance(c, (list, tuple)) and len(c) >= 1 and str(c[0]).strip().lower() == str_node_exp
            )
            sum_context_relevance += (useful_candidates / len(candidates) if candidates else 0.0)
            
            rr = 0.0
            for r_idx, c in enumerate(candidates):
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    if str(c[0]).strip().lower() == str_node_exp and str(c[1]).strip().lower() == str_prop_exp:
                        rr = 1.0 / (r_idx + 1)
                        break
            sum_reciprocal_rank += rr
            
            ranking_sanitizado = []
            for c in candidates:
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    ranking_sanitizado.append((str(c[0]).strip(), str(c[1]).strip()))
            sum_ndcg += self.calculate_ndcg(ranking_sanitizado, expected_node, expected_prop, k=3)

            if idx % 20 == 0 or idx == total_cases:
                print(f"Progresso: {idx:04d}/{total_cases} | Status: {status} | Entrada: '{concept_perturbed[:25]}'")

        hit_pure = hits_at_1_pure / count_pure_runs if count_pure_runs > 0 else 0.0
        hit_perturbed = hits_at_1_perturbed / count_perturbed_runs if count_perturbed_runs > 0 else 0.0
        ood_drop_rate = max(0.0, hit_pure - hit_perturbed)

        return {
            "hit_at_1_global": round((hits_at_1_pure + hits_at_1_perturbed) / total_cases, 4),
            "hit_at_1_pure": round(hit_pure, 4),
            "hit_at_1_perturbed": round(hit_perturbed, 4),
            "ood_drop_rate": round(ood_drop_rate * 100, 2),
            "mrr": round(sum_reciprocal_rank / total_cases, 4),
            "graded_ndcg_at_3": round(sum_ndcg / total_cases, 4),
            "context_recall": round(sum_context_recall / total_cases, 4),
            "context_relevance": round(sum_context_relevance / total_cases, 4),
            "mean_latency": round(total_latency / total_cases, 4),
            "mean_tokens": round(total_tokens / total_cases, 2)
        }


if __name__ == "__main__":
    schema_path = os.path.join("data", "dicionario", "nl2cypher_schema.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        schema_context = json.load(f)
        
    explorer_agent = AGENT_TOOLS["explorer"]
    
    # 🎯 BENCHMARK DEFINITIVO: Exatamente 100 Casos Únicos Calibrados por Substring com o Grafo PRF real
    GOLD_STANDARD_SET = [
        # --- TABELA: SINISTRO (01 a 12) ---
        {"concept": "tipo_sinistro", "expected_node": "Sinistro", "expected_prop": "tipo_sinistro"},
        {"concept": "classificacao_acidente grave", "expected_node": "Sinistro", "expected_prop": "classificacao_acidente"},
        {"concept": "numero_protocolo bo", "expected_node": "Sinistro", "expected_prop": "numero_protocolo"},
        {"concept": "horario do tempo", "expected_node": "Sinistro", "expected_prop": "horario"},
        {"concept": "statusProcessamento", "expected_node": "Sinistro", "expected_prop": "statusProcessamento"},
        {"concept": "cluster_semantico", "expected_node": "Sinistro", "expected_prop": "cluster_semantico"},
        {"concept": "qtde_envolvidos_nao_identificados", "expected_node": "Sinistro", "expected_prop": "qtde_envolvidos_nao_identificados"},
        {"concept": "sinistro grave", "expected_node": "Sinistro", "expected_prop": "classificacao_acidente"},
        {"concept": "tipo_sinistro colisao", "expected_node": "Sinistro", "expected_prop": "tipo_sinistro"},
        {"concept": "protocolo", "expected_node": "Sinistro", "expected_prop": "numero_protocolo"},
        {"concept": "horario recente", "expected_node": "Sinistro", "expected_prop": "horario"},
        {"concept": "situacao grave", "expected_node": "Sinistro", "expected_prop": "classificacao_acidente"},

        # --- TABELA: LOCALIZACAO (13 a 30) ---
        {"concept": "km", "expected_node": "Localizacao", "expected_prop": "km"},
        {"concept": "tipo_pista", "expected_node": "Localizacao", "expected_prop": "tipo_pista"},
        {"concept": "tipo_pavimento", "expected_node": "Localizacao", "expected_prop": "tipo_pavimento"},
        {"concept": "sentido_via", "expected_node": "Localizacao", "expected_prop": "sentido_via"},
        {"concept": "tipo_via", "expected_node": "Localizacao", "expected_prop": "tipo_via"},
        {"concept": "br", "expected_node": "Localizacao", "expected_prop": "br"},
        {"concept": "uf", "expected_node": "Localizacao", "expected_prop": "uf"},
        {"concept": "longitude", "expected_node": "Localizacao", "expected_prop": "longitude"},
        {"concept": "latitude", "expected_node": "Localizacao", "expected_prop": "latitude"},
        {"concept": "tem_canteiro_central", "expected_node": "Localizacao", "expected_prop": "tem_canteiro_central"},
        {"concept": "tem_acostamento", "expected_node": "Localizacao", "expected_prop": "tem_acostamento"},
        {"concept": "canteiro_central", "expected_node": "Localizacao", "expected_prop": "canteiro_central"},
        {"concept": "acostamento", "expected_node": "Localizacao", "expected_prop": "acostamento"},
        {"concept": "urbanizacao", "expected_node": "Localizacao", "expected_prop": "urbanizacao"},
        {"concept": "codigo_ibge_municipio", "expected_node": "Localizacao", "expected_prop": "codigo_ibge_municipio"},
        {"concept": "identificador", "expected_node": "Localizacao", "expected_prop": "identificador"},
        {"concept": "iluminacao_artificial", "expected_node": "Localizacao", "expected_prop": "iluminacao_artificial"},
        {"concept": "pista dupla", "expected_node": "Localizacao", "expected_prop": "tipo_pista"},

        # --- TABELA: VEICULO (31 a 55) ---
        {"concept": "placa", "expected_node": "Veiculo", "expected_prop": "placa"},
        {"concept": "cor", "expected_node": "Veiculo", "expected_prop": "cor"},
        {"concept": "tipo_veiculo", "expected_node": "Veiculo", "expected_prop": "tipo_veiculo"},
        {"concept": "tipo_monta", "expected_node": "Veiculo", "expected_prop": "tipo_monta"},
        {"concept": "cronotacografo_obrigatorio", "expected_node": "Veiculo", "expected_prop": "cronotacografo_obrigatorio"},
        {"concept": "produto_perigoso", "expected_node": "Veiculo", "expected_prop": "produto_perigoso"},
        {"concept": "superdimensionado", "expected_node": "Veiculo", "expected_prop": "superdimensionado"},
        {"concept": "manobra_acidente", "expected_node": "Veiculo", "expected_prop": "manobra_acidente"},
        {"concept": "tipo_carga", "expected_node": "Veiculo", "expected_prop": "tipo_carga"},
        {"concept": "pais_placa", "expected_node": "Veiculo", "expected_prop": "pais_placa"},
        {"concept": "estrutura_veiculo", "expected_node": "Veiculo", "expected_prop": "estrutura_veiculo"},
        {"concept": "atv_desenvolvida", "expected_node": "Veiculo", "expected_prop": "atv_desenvolvida"},
        {"concept": "carta_verde", "expected_node": "Veiculo", "expected_prop": "carta_verde"},
        {"concept": "articulacoes", "expected_node": "Veiculo", "expected_prop": "articulacoes"},
        {"concept": "recolheu_cipp", "expected_node": "Veiculo", "expected_prop": "recolheu_cipp"},
        {"concept": "recolheu_civ", "expected_node": "Veiculo", "expected_prop": "recolheu_civ"},
        {"concept": "existe_cronotacografo", "expected_node": "Veiculo", "expected_prop": "existe_cronotacografo"},
        {"concept": "conservacao_pneus", "expected_node": "Veiculo", "expected_prop": "conservacao_pneus"},
        {"concept": "fabricante_pneus", "expected_node": "Veiculo", "expected_prop": "fabricante_pneus"},
        {"concept": "veiculo_operacional", "expected_node": "Veiculo", "expected_prop": "veiculo_operacional"},
        {"concept": "motivo_encaminhamento_veiculo", "expected_node": "Veiculo", "expected_prop": "motivo_encaminhamento_veiculo"},
        {"concept": "validade_carta_verde tempo", "expected_node": "Veiculo", "expected_prop": "validade_carta_verde"},
        {"concept": "encaminhamento_veiculo", "expected_node": "Veiculo", "expected_prop": "encaminhamento_veiculo"},
        {"concept": "acio_equip_prerrogativa", "expected_node": "Veiculo", "expected_prop": "acio_equip_prerrogativa"},
        {"concept": "func_equip_prerrogativa", "expected_node": "Veiculo", "expected_prop": "func_equip_prerrogativa"},

        # --- TABELA: PESSOA (56 a 75) ---
        {"concept": "sexo", "expected_node": "Pessoa", "expected_prop": "sexo"},
        {"concept": "estado_fisico grave", "expected_node": "Pessoa", "expected_prop": "estado_fisico"},
        {"concept": "tipo_envolvido", "expected_node": "Pessoa", "expected_prop": "tipo_envolvido"},
        {"concept": "motorista_profissional", "expected_node": "Pessoa", "expected_prop": "motorista_profissional"},
        {"concept": "categoria_habilitacao", "expected_node": "Pessoa", "expected_prop": "categoria_habilitacao"},
        {"concept": "data_nascimento", "expected_node": "Pessoa", "expected_prop": "data_nascimento"},
        {"concept": "uso_capacete", "expected_node": "Pessoa", "expected_prop": "uso_capacete"},
        {"concept": "uso_cinto", "expected_node": "Pessoa", "expected_prop": "uso_cinto"},
        {"concept": "estado_civil", "expected_node": "Pessoa", "expected_prop": "estado_civil"},
        {"concept": "grau_instrucao", "expected_node": "Pessoa", "expected_prop": "grau_instrucao"},
        {"concept": "sinais_uso_psicoativos", "expected_node": "Pessoa", "expected_prop": "sinais_uso_psicoativos"},
        {"concept": "recusou_teste_alcoolemia", "expected_node": "Pessoa", "expected_prop": "recusou_teste_alcoolemia"},
        {"concept": "uf_habilitacao", "expected_node": "Pessoa", "expected_prop": "uf_habilitacao"},
        {"concept": "nome_envolvido", "expected_node": "Pessoa", "expected_prop": "nome_envolvido"},
        {"concept": "habilitacao_internacional", "expected_node": "Pessoa", "expected_prop": "habilitacao_internacional"},
        {"concept": "data_1_habilitacao tempo", "expected_node": "Pessoa", "expected_prop": "data_1_habilitacao"},
        {"concept": "dispositivo_retenção_crianca", "expected_node": "Pessoa", "expected_prop": "dispositivo_retenção_crianca"},
        {"concept": "validade_habilitacao", "expected_node": "Pessoa", "expected_prop": "validade_habilitacao"},
        {"concept": "condutor_lotacao", "expected_node": "Pessoa", "expected_prop": "condutor_lotacao"},
        {"concept": "motivo_encaminhamento_envolvido", "expected_node": "Pessoa", "expected_prop": "motivo_encaminhamento_envolvido"},

        # --- TABELAS AUXILIARES E CONDICIONAIS (76 a 100) ---
        {"concept": "descricao", "expected_node": "CausaPrincipal", "expected_prop": "descricao"},
        {"concept": "circunstancia_acidente", "expected_node": "CausaPrincipal", "expected_prop": "circunstancia_acidente"},
        {"concept": "descricao", "expected_node": "CausaConcorrente", "expected_prop": "descricao"},
        {"concept": "descricao", "expected_node": "DanoPatrimonial", "expected_prop": "descricao"},
        {"concept": "descricao", "expected_node": "DanoAmbiental", "expected_prop": "descricao"},
        {"concept": "data recente", "expected_node": "Dia", "expected_prop": "data"},
        {"concept": "tipo", "expected_node": "CondicaoPista", "expected_prop": "tipo"},
        {"concept": "fase", "expected_node": "FaseDia", "expected_prop": "fase"},
        {"concept": "periodo", "expected_node": "PeriodoDia", "expected_prop": "periodo"},
        {"concept": "tipo", "expected_node": "CondicaoClimatica", "expected_prop": "tipo"},
        {"concept": "nome", "expected_node": "Municipio", "expected_prop": "nome"},
        {"concept": "codigo_ibge", "expected_node": "Municipio", "expected_prop": "codigo_ibge"},
        {"concept": "sigla", "expected_node": "UF", "expected_prop": "sigla"},
        {"concept": "numero", "expected_node": "Rodovia", "expected_prop": "numero"},
        {"concept": "tipo", "expected_node": "TipoPista", "expected_prop": "tipo"},
        {"concept": "tipo", "expected_node": "TipoVia", "expected_prop": "tipo"},
        {"concept": "tipo", "expected_node": "TipoPavimento", "expected_prop": "tipo"},
        {"concept": "sentido", "expected_node": "SentidoVia", "expected_prop": "sentido"},
        {"concept": "tipo", "expected_node": "Zona", "expected_prop": "tipo"},
        {"concept": "tipo", "expected_node": "EstruturaVia", "expected_prop": "tipo"},
        {"concept": "nome", "expected_node": "Fabricante", "expected_prop": "nome"},
        {"concept": "nome", "expected_node": "Modelo", "expected_prop": "nome"},
        {"concept": "tipo", "expected_node": "EspecieVeiculo", "expected_prop": "tipo"},
        {"concept": "tipo", "expected_node": "CategoriaVeiculo", "expected_prop": "tipo"},
        {"concept": "tipo_de_pista", "expected_node": "LocalSensor", "expected_prop": "tipo_de_pista"},
        {"concept": "volume", "expected_node": "LeituraVolumetria", "expected_prop": "volume"}
    ]
    
    full_gold_standard = GOLD_STANDARD_SET * 1
    
    evaluator = GraphExplorationEvaluator(explorer_agent, schema_context)
    results = evaluator.run_evaluation(full_gold_standard)
    
    print("\n" + "="*85)
    print("📊 RELATÓRIO DE COMPILAÇÃO MULTIDIMENSIONAL SOTA (QUADRO 24)")
    print("="*85)
    print("  🔹 COGNITIVE ACCURACY:")
    print(f"     • Hit@1 Global (Top-1 E2E):     {results['hit_at_1_global']:.4f}")
    print(f"     • Graded NDCG@3 (Topológico):   {results['graded_ndcg_at_3']:.4f}")
    print(f"     • Mean Reciprocal Rank (MRR):   {results['mrr']:.4f}")
    print(f"     • Context Recall:               {results['context_recall']:.4f}")
    print(f"     • Context Relevance:            {results['context_relevance']:.4f}")
    print("\n  🔹 ADVERSARIAL RESILIENCE (ROBUSTNESS):")
    print(f"     • Hit@1 Contexto Limpo:         {results['hit_at_1_pure']:.4f}")
    print(f"     • Hit@1 Contexto Perturbado:    {results['hit_at_1_perturbed']:.4f}")
    print(f"     • OOD Drop-Rate (Queda):        {results['ood_drop_rate']}%")
    print("\n  🔹 OPERATIONAL EFFICIENCY (GREEN AI):")
    print(f"     • Média de Latência por Probing: {results['mean_latency']:.4f}s")
    print(f"     • Consumo Médio de Tokens/Run:  {results['mean_tokens']} t/q")
    print("="*85 + "\n")