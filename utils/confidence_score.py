import pandas as pd
import numpy as np
import os

# Ruta relativa
base_path = os.path.abspath("../results/tests_final/resultados_globales")

def auditar_calculos():
    try:
        f_df = pd.read_csv(os.path.join(base_path, "master_functionality_metrics.csv"))
        q_df = pd.read_csv(os.path.join(base_path, "master_quality_metrics.csv"))
        r_df = pd.read_csv(os.path.join(base_path, "master_resilience_metrics.csv"))
        t_df = pd.read_csv(os.path.join(base_path, "registro_acumulado_tokens.csv"))
    except Exception as e:
        print(f"Error al cargar archivos: {e}")
        return

    # --- LIMPIEZA PRE-MERGE ---
    # Forzar minúsculas en todos los nombres de columnas de todos los dataframes
    for temp_df in [f_df, q_df, r_df, t_df]:
        temp_df.columns = [c.lower() for c in temp_df.columns]

    # --- UNIFICACIÓN ---
    # Unimos secuencialmente. 
    # Usamos 'suffixes' vacíos o controlados para evitar el caos de columnas duplicadas
    df = f_df.merge(q_df, on="id", suffixes=('', '_q'))
    df = df.merge(r_df, on="id", suffixes=('', '_r'))
    df = df.merge(t_df, on="id", suffixes=('', '_t'))

    # --- CÁLCULO DE COMPONENTES ---
    
    # F: Funcionalidad (pass_rate + exit_code)
    # Buscamos 'exit_code' (que ya forzamos a minúsculas)
    df['F'] = (df['pass_rate'] + (df['exit_code'].apply(lambda x: 100 if x == 0 else 0))) / 2

    # Q: Calidad
    df['Q'] = df['pylint_score'] * 10

    # R: Resiliencia
    # Sumamos self_repair_count y recovery_success_count
    df['R_raw'] = df['self_repair_count'] + df['recovery_success_count']
    df['R'] = (df['R_raw'] / 25) * 100
    df['R'] = df['R'].clip(upper=100)

    # E: Eficiencia (Logarítmica + Scaling)
    # total_tokens y duration_sec ya están en minúsculas por nuestra limpieza inicial
    df['E_log'] = 1 / np.log10(df['total_tokens'] * df['duration_sec'])
    
    e_min = df['E_log'].min()
    e_max = df['E_log'].max()
    df['E'] = ((df['E_log'] - e_min) / (e_max - e_min)) * 100

    # SP: Security Penalty
    df['SP'] = df['bandit_high'] * 5

    # --- CONFIDENCE SCORE ---
    df['CS'] = (df['F'] * 0.40) + (df['Q'] * 0.25) + (df['R'] * 0.20) + (df['E'] * 0.15) - df['SP']

    # --- SALIDA DE AUDITORÍA ---
    pd.set_option('display.max_rows', 50)
    pd.set_option('display.width', 1000)
    
    cols_finales = ['id', 'F', 'Q', 'R', 'E', 'SP', 'CS']
    
    print("\n" + "="*120)
    print(f"{'REVISIÓN FINAL DE MÉTRICAS POR RUN (40 MUESTRAS)':^120}")
    print("="*120)
    # Ordenamos por CS para ver quiénes son tus "punteros"
    print(df[cols_finales].sort_values(by='CS', ascending=False))
    print("="*120)
    
    print(f"\nResumen Estadístico del CS:")
    print(df['CS'].describe())

    df.to_csv(os.path.join(base_path, "master_consolidado.csv"), index=False)
    print("\n[SISTEMA] Archivo master_consolidado.csv listo para análisis en Jupyter.")

if __name__ == "__main__":
    auditar_calculos()