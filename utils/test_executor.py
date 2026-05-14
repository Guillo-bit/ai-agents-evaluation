import os
import sys
import importlib.util
import csv
from collections import defaultdict

def test_funcionalidad_basica(ruta_codigo):
    puntos = 0
    total_puntos = 4
    detalles = []

    archivos = [f for f in os.listdir(ruta_codigo) if f.endswith('.py')]
    if not archivos:
        return 0, "No se encontraron archivos .py"

    # 1. Test de Compilación (Sintaxis) - 25%
    try:
        for file in archivos:
            with open(os.path.join(ruta_codigo, file), 'r', encoding='utf-8') as f:
                compile(f.read(), file, 'exec')
        puntos += 1
        detalles.append("Sintaxis OK")
    except Exception as e:
        detalles.append(f"Error Sintaxis: {str(e)[:30]}")

    # 2. Test de Importación - 25%
    try:
        for file in archivos:
            spec = importlib.util.spec_from_file_location("modulo_test", os.path.join(ruta_codigo, file))
            foo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(foo)
        puntos += 1
        detalles.append("Importación OK")
    except Exception as e:
        detalles.append(f"Fallo Importación: {str(e)}")

    # 3. Estructura (Main/Clases) - 25%
    has_logic = False
    for file in archivos:
        with open(os.path.join(ruta_codigo, file), 'r', encoding='utf-8') as f:
            content = f.read()
            if "def " in content or "class " in content or "if __name__ ==" in content:
                has_logic = True
                break
    if has_logic:
        puntos += 1
        detalles.append("Estructura Detectada")
    
    # 4. Integridad de Contenido - 25%
    if all(os.path.getsize(os.path.join(ruta_codigo, f)) > 150 for f in archivos):
        puntos += 1
        detalles.append("Contenido OK")

    pass_rate = (puntos / total_puntos) * 100
    return pass_rate, " | ".join(detalles)

def ejecutar_paso_c_final():
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "final_test"))
    results_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "tests_final"))
    global_path = os.path.join(results_base, "resultados_globales")
    os.makedirs(global_path, exist_ok=True)

    agentes = ["claude", "codex"]
    estrategias = ["secciones", "subagentes"]
    master_data = []
    stats_f = defaultdict(list)

    print("="*110)
    print(f"{'ID':<25} | {'RATE':<8} | {'ESTADO DE ARCHIVOS':<25} | {'LOG RESUMIDO'}")
    print("-"*110)

    for agente in agentes:
        for est in estrategias:
            for run in range(1, 11):
                run_id = f"{agente}_{est}_{run}"
                run_path = os.path.join(base_path, agente, est, f"run_{run}", "code")
                output_dir = os.path.join(results_base, agente, est, f"run_{run}")
                os.makedirs(output_dir, exist_ok=True)

                if os.path.exists(run_path):
                    rate, log_msg = test_funcionalidad_basica(run_path)
                    
                    # Guardar Reporte Individual
                    report_path = os.path.join(output_dir, "test_report.txt")
                    with open(report_path, "w", encoding='utf-8') as f:
                        f.write(f"Reporte Funcional: {run_id}\nPass Rate: {rate}%\nDetalles: {log_msg}\n")

                    master_data.append({
                        "id": run_id, "agente": agente, "estrategia": est, "run": run, "pass_rate": rate
                    })
                    stats_f[f"{agente}_{est}"].append(rate)

                    print(f"{run_id:<25} | {rate:<8.1f} | Guardado en run_{run:<3} | {log_msg[:40]}...")

    # Guardar CSV Maestro
    master_file = os.path.join(global_path, "master_functionality_metrics.csv")
    with open(master_file, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["id", "agente", "estrategia", "run", "pass_rate"])
        writer.writeheader()
        writer.writerows(master_data)

    print("="*110)
    print(f"\n[OK] CSV MAESTRO GENERADO: {master_file}")
    print(f"[OK] 40 REPORTES INDIVIDUALES GENERADOS/SOBREESCRITOS.")
    print("-" * 110)
    for grupo, rates in stats_f.items():
        avg = sum(rates) / len(rates)
        print(f"GRUPO: {grupo:<30} | PROMEDIO FINAL: {avg:.2f}%")

if __name__ == "__main__":
    ejecutar_paso_c_final()