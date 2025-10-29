from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import time
import sys

def main():
    # Configurar Spark con más opciones para la UI
    spark = SparkSession.builder \
        .appName("Tarea3-Detallado") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.ui.port", "4040") \
        .config("spark.driver.memory", "2g") \
        .config("spark.executor.memory", "2g") \
        .config("spark.eventLog.enabled", "true") \
        .config("spark.eventLog.dir", "/tmp/spark-events") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("INFO")  # Cambiar a INFO para ver más detalles
    
    try:
        print("=" * 70)
        print("SPARK INICIADO - Interfaz: http://192.168.0.36:4040")
        print("Esperando 5 segundos para que la UI se inicialice...")
        print("=" * 70)
        time.sleep(5)  # Dar tiempo a que la UI se inicialice
        
        # JOB 1: Cargar datos
        print("\n>>> EJECUTANDO JOB 1: Carga de datos")
        df_raw = spark.read \
            .option("header", "true") \
            .option("delimiter", ",") \
            .option("quote", "\"") \
            .option("inferSchema", "true") \
            .csv("tasa_cambio_real.csv")
        
        print("Estructura inicial:")
        df_raw.show(5, truncate=False)
        print(f"Número de columnas: {len(df_raw.columns)}")
        print(f"Columnas: {df_raw.columns}")
        
        time.sleep(2)  # Pausa para ver el job en la UI
        
        # JOB 2: Procesar datos
        print("\n>>> EJECUTANDO JOB 2: Procesamiento de datos")
        if len(df_raw.columns) == 1:
            df_processed = df_raw.withColumn(
                "split_cols", 
                F.split(F.col(df_raw.columns[0]), ",")
            ).filter(F.size("split_cols") >= 4).select(
                F.trim(F.col("split_cols").getItem(0)).alias("VALOR"),
                F.trim(F.regexp_replace(F.col("split_cols").getItem(1), "\"", "")).alias("UNIDAD"),
                F.trim(F.regexp_replace(F.col("split_cols").getItem(2), "\"", "")).alias("VIGENCIADESDE"),
                F.trim(F.regexp_replace(F.col("split_cols").getItem(3), "\"", "")).alias("VIGENCIAHASTA")
            )
        else:
            df_processed = df_raw
        
        print("Datos procesados:")
        df_processed.show(10)
        time.sleep(2)
        
        # JOB 3: Limpieza de datos
        print("\n>>> EJECUTANDO JOB 3: Limpieza de datos")
        df_clean = df_processed.filter(
            F.col("VALOR").isNotNull() & 
            F.col("VALOR").startswith("$")
        ).withColumn(
            "VALOR_LIMPIO",
            F.regexp_replace(F.regexp_replace(F.col("VALOR"), "\\$", ""), ",", ".")
        ).withColumn(
            "VALOR_NUMERICO",
            F.col("VALOR_LIMPIO").cast("double")
        ).filter(F.col("VALOR_NUMERICO").isNotNull())
        
        print("Datos limpios:")
        df_clean.select("VALOR", "VALOR_NUMERICO").show(10)
        time.sleep(2)
        
        # JOB 4: Análisis estadístico
        print("\n>>> EJECUTANDO JOB 4: Análisis estadístico")
        df_stats = df_clean.describe("VALOR_NUMERICO")
        print("Estadísticas descriptivas:")
        df_stats.show()
        time.sleep(2)
        
        # JOB 5: Ordenamiento
        print("\n>>> EJECUTANDO JOB 5: Ordenamiento de valores")
        df_ordenado = df_clean.orderBy(F.col("VALOR_NUMERICO").desc())
        print("Top 10 valores más altos:")
        df_ordenado.select("VALOR_NUMERICO", "VIGENCIADESDE", "VIGENCIAHASTA").show(10)
        time.sleep(2)
        
        # JOB 6: Agregaciones complejas
        print("\n>>> EJECUTANDO JOB 6: Agregaciones complejas")
        df_agregado = df_clean.agg(
            F.count("*").alias("total_registros"),
            F.mean("VALOR_NUMERICO").alias("promedio"),
            F.stddev("VALOR_NUMERICO").alias("desviacion_std"),
            F.max("VALOR_NUMERICO").alias("maximo"),
            F.min("VALOR_NUMERICO").alias("minimo")
        )
        print("Resumen agregado:")
        df_agregado.show()
        
        # Resultados finales
        total = df_clean.count()
        max_valor = df_agregado.first()["maximo"]
        
        print("\n" + "=" * 70)
        print("RESUMEN FINAL:")
        print(f"Total de registros válidos: {total}")
        print(f"Valor máximo encontrado: {max_valor}")
        print("=" * 70)
        
        # Mantener Spark activo para ver la UI
        print("\n🎯 Spark UI disponible en: http://192.168.0.36:4040")
        print("📊 Deberías ver 6 jobs completados en la pestaña 'Jobs'")
        print("⏹️  Presiona Ctrl+C para detener Spark...")
        
        while True:
            time.sleep(10)
            print("Spark aún ejecutándose... Ve a http://192.168.0.36:4040")
            
    except KeyboardInterrupt:
        print("\nDeteniendo Spark...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        spark.stop()
        print("Spark detenido.")

if __name__ == "__main__":
    main()
