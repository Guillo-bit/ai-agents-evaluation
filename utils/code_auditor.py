import subprocess
import os
import glob
import re
import csv
from collections import defaultdict

def extraer_pylint_score(output):
    match = re.search(r"rated at (\d+\.\d+)/10", output)
    return float(match.group(1)) if match else 0.0

def extraer_bandit_high(output):
    match = re.search(r"High: (\d+)", output)
    return int(match.group(1)) if match else 0

def ejecutar_auditoria_final_paso_b():
    # Configuración de rutas
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "final_test"))
    results_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "tests_final"))
    global_path = os.path.join(results_base, "resultados_globales")
    
    os.makedirs(global_path, exist_ok=True)
    
    agentes = ["claude", "codex"]
    estrategias = ["secciones", "subagentes"]
    
    master_data = []
    stats_q = defaultdict(lambda: {"pylint": [], "bandit": []})

    print("="*95)
    print(f"{'ID':<25} | {'PYLINT (0-10)':<15} | {'BANDIT HIGH':<15} | {'ESTADO'}")
    print("-"*95)

    for agente in agentes:
        for est in estrategias:
            for run in range(1, 11):
                run_id = f"{agente}_{est}_{run}"
                run_path = os.path.join(base_path, agente, est, f"run_{run}", "code")
                output_dir = os.path.join(results_base, agente, est, f"run_{run}")
                os.makedirs(output_dir, exist_ok=True)
                
                if os.path.exists(run_path):
                    python_files = glob.glob(os.path.join(run_path, "*.py"))
                    if python_files:
                        # 1. Pylint: Ejecución, Extracción y Guardado
                        p_res = subprocess.run(["pylint"] + python_files, capture_output=True, text=True)
                        score = extraer_pylint_score(p_res.stdout)
                        with open(os.path.join(output_dir, "pylint_report.txt"), "w") as f:
                            f.write(p_res.stdout)
                        
                        # 2. Bandit: Ejecución, Extracción y Guardado
                        b_res = subprocess.run(["bandit", "-r", run_path], capture_output=True, text=True)
                        high_issues = extraer_bandit_high(b_res.stdout)
                        with open(os.path.join(output_dir, "bandit_report.txt"), "w") as f:
                            f.write(b_res.stdout)

                        # Acumular para CSV y Estadísticas
                        master_data.append({
                            "id": run_id, "agente": agente, "estrategia": est, "run": run,
                            "pylint_score": score, "bandit_high": high_issues
                        })
                        stats_q[f"{agente}_{est}"]["pylint"].append(score)
                        stats_q[f"{agente}_{est}"]["bandit"].append(high_issues)

                        print(f"{run_id:<25} | {score:<15.2f} | {high_issues:<15} | OK")
                    else:
                        print(f"{run_id:<25} | {'-'*15} | {'-'*15} | NO .PY FILES")
                else:
                    print(f"{run_id:<25} | {'-'*15} | {'-'*15} | RUTA NO ENCONTRADA")

    # GUARDAR CSV MAESTRO
    master_file = os.path.join(global_path, "master_quality_metrics.csv")
    with open(master_file, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["id", "agente", "estrategia", "run", "pylint_score", "bandit_high"])
        writer.writeheader()
        writer.writerows(master_data)

    # Resumen Final en Consola para validación visual rápida
    print("="*95)
    print(f"\n{'RESUMEN ESTADÍSTICO GUARDADO (PROMEDIOS)':<50}")
    print("-"*95)
    for grupo, data in stats_q.items():
        avg_pylint = sum(data["pylint"]) / len(data["pylint"]) if data["pylint"] else 0
        avg_bandit = sum(data["bandit"]) / len(data["bandit"]) if data["bandit"] else 0
        print(f"{grupo:<35} | AVG PYLINT: {avg_pylint:<6.2f} | AVG BANDIT: {avg_bandit:.2f}")

if __name__ == "__main__":
    ejecutar_auditoria_final_paso_b()
    print(f"\n[EXITO] CSV maestro y 80 reportes .txt generados/actualizados.")