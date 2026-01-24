import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generar_grafico_tesis(csv_path):
    if not os.path.exists(csv_path):
        print(f"Error: No se encontró el archivo {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Crear el histograma
    sns.histplot(df['Similitud_Coseno'], bins=15, kde=True, color='skyblue')
    
    plt.title('Distribución de Similitud Semántica (Original vs Armonizado)', fontsize=14)
    plt.xlabel('Similitud de Coseno (1.0 = Sin cambios)', fontsize=12)
    plt.ylabel('Frecuencia (Cantidad de Segmentos)', fontsize=12)
    
    output_name = 'grafico_armonizacion_tesis.png'
    plt.savefig(output_name, dpi=300)
    print(f"Gráfico guardado exitosamente como: {os.path.abspath(output_name)}")

if __name__ == "__main__":
    # Ruta al CSV que generó el evaluador
    ruta_csv = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\src\harmonizer\validation\analisis_tesis_final.csv"
    generar_grafico_tesis(ruta_csv)