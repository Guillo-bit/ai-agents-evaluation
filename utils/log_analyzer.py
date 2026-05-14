import os
import re
import csv
from collections import defaultdict

def clean_ansi(text):
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)

def analizar_y_guardar_resiliencia():
    # Configuración de rutas
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "final_test"))
    results_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "tests_final"))
    global_path = os.path.join(results_base, "resultados_globales")
    
    os.makedirs(global_path, exist_ok=True)
    
    agentes = ["claude", "codex"]
    estrategias = ["secciones", "subagentes"]
    
    master_data = []
    stats = defaultdict(lambda: {"rep": [], "rec": []})

    print("="*85)
    print(f"{'AGENTE':<10} | {'ESTRATEGIA':<12} | {'RUN':<5} | {'REPARACIONES':<12} | {'RECOVERY'}")
    print("-"*85)

    for agente in agentes:
        for est in estrategias:
            for run in range(1, 11):
                run_id = f"{agente}_{est}_{run}"
                log_path = os.path.join(base_path, agente, est, f"run_{run}", "execution_log.txt")
                output_dir = os.path.join(results_base, agente, est, f"run_{run}")
                os.makedirs(output_dir, exist_ok=True)
                
                if os.path.exists(log_path):
                    with open(log_path, 'r', errors='ignore') as f:
                        contenido = clean_ansi(f.read())
                    
                    repairs = len(re.findall(r"(re-running|correcting|fixing|retry|retrying)", contenido, re.I))
                    recovery = len(re.findall(r"(error|failed|traceback|exception).*?(edit|write|run|python|apply)", contenido, re.S | re.I))

                    # 1. Guardar para el CSV Maestro
                    master_data.append({
                        "id": run_id,
                        "agente": agente,
                        "estrategia": est,
                        "run": run,
                        "self_repair_count": repairs,
                        "recovery_success_count": recovery
                    })

                    # 2. Guardar reporte individual (Evidencia por Run)
                    with open(os.path.join(output_dir, "resilience_extraction.txt"), "w") as f:
                        f.write(f"Análisis de Resiliencia para {run_id}\n")
                        f.write(f"{'='*30}\n")
                        f.write(f"Reparaciones detectadas: {repairs}\n")
                        f.write(f"Recuperaciones exitosas: {recovery}\n")

                    stats[f"{agente}_{est}"]["rep"].append(repairs)
                    stats[f"{agente}_{est}"]["rec"].append(recovery)

                    print(f"{agente:<10} | {est:<12} | {run:<5} | {repairs:<12} | {recovery}")

    # GUARDAR CSV MAESTRO
    master_file = os.path.join(global_path, "master_resilience_metrics.csv")
    with open(master_file, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["id", "agente", "estrategia", "run", "self_repair_count", "recovery_success_count"])
        writer.writeheader()
        writer.writerows(master_data)

    # Mostrar Resumen Final
    print("="*85)
    print(f"\n{'RESUMEN ESTADÍSTICO GUARDADO':<45}")
    print("-"*85)
    for grupo, data in stats.items():
        avg_rep = sum(data["rep"]) / len(data["rep"]) if data["rep"] else 0
        avg_rec = sum(data["rec"]) / len(data["rec"]) if data["rec"] else 0
        print(f"{grupo:<35} | AVG REP: {avg_rep:<5.2f} | AVG REC: {avg_rec:.2f}")

if __name__ == "__main__":
    analizar_y_guardar_resiliencia()
    print(f"\n[ÉXITO] Archivos creados en /results/tests_final/")