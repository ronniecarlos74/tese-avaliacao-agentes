# ===================================================================
# ARQUIVO: eval_temporal_extractor_agent.py
# AVALIAÇÃO DO AGENTE 13: TemporalConstraintExtractor (V10.3)
# Métricas: Exact Match (EM), Slot Accuracy
# ===================================================================

import os
import sys
import json
import time
import logging
from datetime import datetime
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── CORREÇÃO DE ESCOPO DE DIRETÓRIO ───
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
src_dir = os.path.join(root_dir, "src")
if root_dir not in sys.path: sys.path.insert(0, root_dir)
if src_dir not in sys.path: sys.path.insert(0, src_dir)
# ───────────────────────────────────────

try:
    from agents import TemporalConstraintExtractor
except ImportError as e:
    logging.critical(f"❌ Erro ao importar a classe: {e}")
    sys.exit(1)


def load_gold_standard(filename: str = "gold_standard_temporal_extractor.json"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, filename)
    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_dict(d: dict) -> dict:
    """Padroniza strings e remove nulos para uma comparação matemática justa."""
    if not isinstance(d, dict): return {}
    norm = {}
    for k, v in d.items():
        if v is not None and v != "" and v != [] and not str(k).startswith("_"):
            val = str(v).lower().strip() if isinstance(v, str) else v
            norm[str(k).lower().strip()] = val
    return norm

def run_temporal_evaluation():
    logging.info("🚀 Iniciando Avaliação do TemporalConstraintExtractor (V10.3)...")
    
    gs_data = load_gold_standard()
    temporal_agent = TemporalConstraintExtractor("TemporalExtractor")
    
    logs = []
    exact_matches = 0
    total_slots_expected = 0
    total_slots_correct = 0
    
    for idx, item in enumerate(gs_data, 1):
        q_id = item["id"]
        query = item["query"]
        expected_raw = item.get("expected_slots", {})
        expected_norm = normalize_dict(expected_raw)
        
        logging.info(f"🔍 Avaliando [{idx}/{len(gs_data)}] ID: {q_id}")
        
        t0 = time.perf_counter()
        
        try:
            # Data de referência fixa (Agosto 2023) para testes determinísticos
            result = temporal_agent.execute_task(
                question=query, 
                params={}, 
                reference_date=datetime(2023, 8, 1) 
            )
            lat_ms = (time.perf_counter() - t0) * 1000
            
            extracted_raw = result.get("updated_params", {})
            extracted_norm = normalize_dict(extracted_raw)
            
            # --- CÁLCULO DAS MÉTRICAS ---
            is_exact = (expected_norm == extracted_norm)
            if is_exact:
                exact_matches += 1
                status = "EXACT_MATCH"
            else:
                status = "MISMATCH"
                
            total_slots_expected += len(expected_norm)
            for k, v in expected_norm.items():
                if k in extracted_norm and extracted_norm[k] == v:
                    total_slots_correct += 1
            # -----------------------------
            
        except Exception as e:
            logging.error(f"❌ Erro na inferência: {e}")
            extracted_norm = {"erro": str(e)}
            status = "ERROR"
            lat_ms = (time.perf_counter() - t0) * 1000

        logs.append({
            "id": q_id,
            "query": query,
            "expected": expected_norm,
            "extracted": extracted_norm,
            "status": status,
            "latency_ms": round(lat_ms, 2)
        })

    # Cálculos Finais
    total_items = len(gs_data)
    em_rate = (exact_matches / total_items) * 100 if total_items > 0 else 0
    slot_accuracy = (total_slots_correct / total_slots_expected) * 100 if total_slots_expected > 0 else 0
    
    # --- SAÍDA NO TERMINAL ---
    print("\n" + "="*80)
    print("📊 RESULTADOS DA AVALIAÇÃO - TEMPORAL EXTRACTOR (Simbólico / Regex)")
    print("="*80)
    print(f"Total de Frases Avaliadas : {total_items}")
    print(f"Exact Match (EM)          : {em_rate:.2f}% (Acerto absoluto de todos os campos da frase)")
    print(f"Slot Accuracy (Precisão)  : {slot_accuracy:.2f}% ({total_slots_correct}/{total_slots_expected} campos corretos)")
    print("-" * 80)
    print("MATRIZ DE CONFORMIDADE:")
    print(f"✅ Acertos Integrais (Exact Match) : {exact_matches}")
    print(f"⚠️ Divergências                    : {total_items - exact_matches}")
    
    # Exibe exemplos de divergência, se houver
    if total_items > exact_matches:
        print("\n🔍 ANÁLISE DE DIVERGÊNCIAS (MISMATCHES):")
        for log in [l for l in logs if l["status"] == "MISMATCH"]:
            print(f"  [{log['id']}] Frase: '{log['query']}'")
            print(f"    - Esperado : {log['expected']}")
            print(f"    - Extraído : {log['extracted']}")
    print("="*80)

    # Salvando Relatório
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_filepath = os.path.join(script_dir, f"eval_results_temporal_{timestamp_str}.json")
    
    export_payload = {
        "metadata": {
            "agent": "TemporalConstraintExtractor",
            "metrics": {
                "ExactMatch": em_rate,
                "SlotAccuracy": slot_accuracy
            }
        },
        "logs": logs
    }
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, ensure_ascii=False, indent=2)
    logging.info(f"💾 Relatório salvo em: {output_filepath}")

if __name__ == "__main__":
    run_temporal_evaluation()