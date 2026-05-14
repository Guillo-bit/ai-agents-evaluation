import subprocess
import time
import os
from opik import Opik, track

client = Opik(project_name="Auditoria_Final")

@track
def validar_despliegue(agente, run, code_path):
    print(f"Auditando: {agente} - Run {run}...")
    
    # 1. Instalar dependencias dentro de la carpeta del run
    subprocess.run(
        "pip install -r requirements.txt",
        shell=True, cwd=code_path, capture_output=True
    )

    start = time.time()
    success = False
    error = ""

    try:
        # 2. Intentar levantar Streamlit
        # Usamos 'headless' para que no intente abrir el navegador
        process = subprocess.Popen(
            "streamlit run app.py --server.headless true",
            shell=True, cwd=code_path,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

        # Esperamos 12 segundos para dar margen a que cargue la DB
        time.sleep(12)

        if process.poll() is None: # Si el proceso sigue vivo, es un éxito
            success = True
            process.terminate()
        else:
            _, stderr = process.communicate()
            error = stderr
    except Exception as e:
        error = str(e)

    return {
        "agente": agente,
        "run": run,
        "success": success,
        "time_to_ready": time.time() - start,
        "error": error
    }

if __name__ == "__main__":
    base_dir = "./runs/final_test"
    for folder in os.listdir(base_dir):
        if "run_" in folder:
            parts = folder.split("_")
            num_run = parts[1]
            agente_name = parts[2]
            path = os.path.join(base_dir, folder, "code")
            
            res = validar_despliegue(agente_name, num_run, path)
            print(f"Resultado: {res['success']} {'[OK]' if res['success'] else '[ERROR]'}")
    
    client.flush()