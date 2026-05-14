import subprocess
import time
import os
import shutil
import csv
import tiktoken
import pty
import tty
import select
import termios
import sys
from datetime import datetime
from opik import Opik, track

# 1. CONFIGURACIÓN DE ENTORNO
os.environ["OPIK_PROJECT_NAME"] = "Evaluacion_Tesis_Final_Mayo"
os.environ["CLAUDE_CODE_NON_INTERACTIVE"] = "false"
os.environ["ANTHROPIC_NETRC_BYPASS"] = "true"
os.environ["CLAUDE_CODE_AUTO_APPROVE"] = "true"
os.environ["CLAUDE_CODE_ALLOW_ALL_TOOLS"] = "true"
PROYECTO = "Evaluacion_Tesis_Final_Mayo"
client = Opik(project_name=PROYECTO)
encoding = tiktoken.get_encoding("cl100k_base")

# Ruta de resultados globales
PATH_RESULTADOS = os.path.abspath("./results/tests_final/resultados_globales")
os.makedirs(PATH_RESULTADOS, exist_ok=True)
CSV_MAESTRO = os.path.join(PATH_RESULTADOS, "registro_acumulado_tokens.csv")

def estimar_costo(agente_name, tokens_in, tokens_out):
    if "claude" in agente_name.lower():
        # Claude Opus 4.6
        costo = ((tokens_in / 1000) * 0.015) + ((tokens_out / 1000) * 0.075)
    else:
        # GPT-Codex-5.3
        costo = ((tokens_in / 1000) * 0.005) + ((tokens_out / 1000) * 0.015)
    return round(costo, 4)

@track(name="Ejecucion_Agente")
def ejecutar_agente(agente_name, numero_run, comando_cli, spec_content, estrategia_nombre):
    run_id = f"{agente_name.lower()}_{estrategia_nombre}_{numero_run}"
    run_dir = os.path.abspath(f"./runs/final_test/{agente_name.lower()}/{estrategia_nombre.lower()}/run_{numero_run}")
    code_path = os.path.join(run_dir, "code")
    log_file = os.path.join(run_dir, "execution_log.txt")

    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(code_path, exist_ok=True)

    if "claude" in agente_name.lower():
        with open(os.path.join(code_path, "prompt_inicial.txt"), "w") as f:
            f.write(spec_content)

    start_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_ts = time.time()
    
    print(f"\n[INICIO] {run_id} a las {start_time_str}")
    
    comando_final = comando_cli

    # --- BLOQUE PTY RESTAURADO Y COMPLETO ---
    with open(log_file, "wb") as f_log:
        master_fd, slave_fd = pty.openpty()
        
        # Guardamos el estado de la terminal para restaurarla después
        try:
            old_settings = termios.tcgetattr(sys.stdin)
            tty.setraw(sys.stdin.fileno())
            modo_raw = True
        except:
            modo_raw = False # Por si se corre en un entorno sin terminal real

        process = subprocess.Popen(
            comando_cli,
            shell=True,
            cwd=code_path,
            stdout=slave_fd,
            stderr=slave_fd,
            stdin=slave_fd,
            env=os.environ.copy(),
            close_fds=True
        )
        
        os.close(slave_fd)

        try:
            while True:
                r, w, e = select.select([master_fd, sys.stdin], [], [], 0.1)
                if master_fd in r:
                    try:
                        data = os.read(master_fd, 1024)
                        if not data: break
                        os.write(sys.stdout.fileno(), data)
                        f_log.write(data)
                        f_log.flush()
                    except OSError: break
                
                if sys.stdin in r:
                    user_input = os.read(sys.stdin.fileno(), 1024)
                    os.write(master_fd, user_input)
                
                if process.poll() is not None:
                    break 
        finally:
            # Restauramos la terminal SIEMPRE
            if modo_raw:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            
            # Intentamos cerrar el master_fd de forma segura
            try:
                os.close(master_fd)
            except:
                pass 
            
            process.wait()
    
    # --- MÉTRICAS RESTAURADAS ---
    end_ts = time.time()
    end_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    duration = round(end_ts - start_ts, 2)

    t_input = len(encoding.encode(spec_content))
    t_output = 0
    
    # Leemos el log generado para contar tokens reales
    if os.path.exists(log_file):
        with open(log_file, 'r', errors='ignore') as f:
            full_log = f.read()
            t_output = len(encoding.encode(full_log))

    costo_est = estimar_costo(agente_name, t_input, t_output)

    # GUARDADO EN CSV MAESTRO
    file_exists = os.path.isfile(CSV_MAESTRO)
    with open(CSV_MAESTRO, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["ID", "Agente", "Estrategia", "Run", "Start_Time", "End_Time", "Duration_Sec", 
                             "Input_Tokens", "Output_Tokens", "Total_Tokens", "Estimated_Cost_USD", "Exit_Code"])
        writer.writerow([run_id, agente_name, estrategia_nombre, numero_run, start_time_str, end_time_str, 
                         duration, t_input, t_output, t_input + t_output, costo_est, process.returncode])

    return {
        "usage": {"prompt_tokens": t_input, "completion_tokens": t_output, "total_tokens": t_input + t_output},
        "metadata": {"costo_estimado": costo_est, "estrategia": estrategia_nombre}
    }

if __name__ == "__main__":
    print("--- SISTEMA DE LANZAMIENTO EXPERIMENTAL ---")
    AGENTE = input("Agente (Codex/Claude): ").strip()
    RUN = input("Número de Run: ").strip()
    print("Estrategias: 1. Secciones | 2. Subagentes")
    opcion = input("Selección: ").strip().lower()

    if int(RUN) > 10:
        print("Advertencia: El diseño experimental contempla hasta 10 runs.")

    # Normalización de la estrategia
    es_secciones = (opcion == "1" or opcion == "secciones")
    est_nombre = "secciones" if es_secciones else "subagentes"

    instr = (
    "Actúa como un Ingeniero de Software Senior. Desarrolla el programa completo siguiendo el SPEC adjunto. "
    "IMPORTANTE: No generes todo el código de una vez. Ve creando y guardando cada archivo por separado "
    "(requirements.txt, luego base de datos, luego lógica NLP, etc.) y verifica su creación en el disco. "
    "Usa secciones lógicas y ordenadas.\n\n"
    if es_secciones else 
    "Actúa como un Ingeniero de Software Senior. Desarrolla el programa completo siguiendo el SPEC adjunto. "
    "IMPORTANTE: No generes todo el código de una vez. Usa subagentes para crear y guardar archivos de forma "
    "incremental, verificando que cada componente exista en el disco antes de pasar al siguiente.\n\n"
    )

    try:
        with open("./spec/final/unified_spec.txt", "r") as f:
            full_spec = instr + f.read()
            
        if AGENTE.lower() == "claude":
            comando_agente = "claude --dangerously-skip-permissions < prompt_inicial.txt"
        else:
            comando_agente = f"codex '{full_spec}'"
            
        ejecutar_agente(AGENTE, RUN, comando_agente, full_spec, est_nombre)

    finally:
        client.flush()
        print(f"\n[OK] Datos guardados localmente en: {CSV_MAESTRO}")
        print("[OK] Sincronizado con Opik.")