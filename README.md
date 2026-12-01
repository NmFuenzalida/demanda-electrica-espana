# Pronóstico horario de demanda eléctrica en España

Proyecto de Nicolás Morales para la Formativa 5 de Semana 8 de IDA300, Estima la demanda eléctrica nacional (MW) con 24 horas de anticipación y mide el error frente a la persistencia diaria. Ajusta con datos de 2015–2016 y valida en 2017. El año 2018 queda reservado para la evaluación final, en una etapa posterior.

## Lectura del informe

El [informe de la Formativa 5](reports/Morales_Nicolas_Semana8_DesarrolloSolucion.pdf) reúne el código, las capturas y la interpretación de los resultados. El [cuaderno ejecutado](notebooks/DesarrolloSolucion_S8.ipynb) conserva las salidas de los tres ejemplos.

| Ejemplo | Páginas del PDF | Resultado que se puede comprobar |
| --- | --- | --- |
| 1. Integrar demanda y clima | 5–6 | La unión conserva las 26.304 horas del período 2015–2017. |
| 2. Pronosticar con 24 horas de anticipación | 7–8 | Para el 1 de marzo de 2017 a las 12:00 de Madrid se muestra qué información estaba disponible al emitir el pronóstico el día anterior. |
| 3. Evaluar el error | 9–10 | Sobre 8.754 horas comunes de 2017, el MAE de V2 es 1.672,8 MW y el de la persistencia diaria es 2.416,1 MW. |

La justificación de las fuentes está en la página 12. La bitácora y la declaración de autoría están en la página 13.

## Organización

| Ruta | Contenido |
| --- | --- |
| [data/](data/README.md) | Los dos CSV originales y su ficha (procedencia, licencia, período y huellas SHA-256). |
| [src/demanda.py](src/demanda.py) | Funciones de integración de datos, pronóstico y evaluación. |
| [notebooks/DesarrolloSolucion_S8.ipynb](notebooks/DesarrolloSolucion_S8.ipynb) | Cuaderno ejecutado, con los tres ejemplos y sus salidas. |
| [results/](results) | Predicciones por hora y métricas en CSV. |
| [figures/](figures) | Capturas de la ejecución y esquemas del informe. |
| [reports/](reports) | Informe de la actividad en PDF. |
| `requirements.txt` | Versiones de las dependencias. |

## Reproducir

Probado con **Python 3.13.12** en Windows 11 de 64 bits. Los datos vienen incluidos: no se necesita cuenta de Kaggle ni descargarlos. La instalación de dependencias sí requiere conexión a internet.

Ejecute los comandos en PowerShell desde la carpeta que contiene este README y `requirements.txt`.

1. Crear el entorno e instalar las dependencias:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Ejecutar el cuaderno completo con un kernel nuevo (sobrescribe sus salidas y los CSV de `results/`):

   ```powershell
   .venv\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks/DesarrolloSolucion_S8.ipynb
   ```

3. Abrirlo de forma interactiva y usar *Kernel → Restart Kernel and Run All Cells*:

   ```powershell
   .venv\Scripts\python -m jupyterlab notebooks/DesarrolloSolucion_S8.ipynb
   ```

   Escribir `jupyterlab` junto. Con `jupyter lab` (separado) puede abrirse otra instalación de Jupyter que ya esté en el `PATH` del equipo.

En macOS o Linux (no probado) se usa `.venv/bin/python` en lugar de `.venv\Scripts\python`.

Los CSV de resultados quedan en `results/`, las salidas dentro del propio cuaderno y el informe se abre en [reports/](reports/Morales_Nicolas_Semana8_DesarrolloSolucion.pdf). Al ejecutar no se regeneran las capturas ni el informe.

## Qué comprobar

| Dato | Valor esperado |
| --- | --- |
| Horas 2015–2017 antes y después de unir | 26.304 y 26.304 |
| Predictores V1, V2, V3 | 30, 33, 39 |
| Hora seguida | emisión 2017-02-28 12:00, objetivo 2017-03-01 12:00 (Madrid) |
| Horas de 2017 evaluadas | 8.754, las mismas para todos los métodos |

| Método (`metodo`) | MAE (MW) | Reducción vs. persistencia diaria |
| --- | ---: | ---: |
| Persistencia diaria (`persist_diaria`) | 2.416,1 | 0,0 % |
| Persistencia semanal (`persist_semanal`) | 2.639,2 | −9,2 % |
| V1: historial | 1.804,1 | 25,3 % |
| V2: + calendario | 1.672,8 | 30,8 % |
| V3: + clima disponible al emitir | 1.692,4 | 30,0 % |
| Operador (referencia externa) | 314,1 | 87,0 % |

Son resultados de **validación en 2017**. La meta del proyecto (reducir el MAE al menos un 25 %) se contrasta en la evaluación final de 2018. El pronóstico del operador usa otra información y su momento de emisión no está documentado en el conjunto de datos, por lo que solo sirve de referencia.

Las celdas del cuaderno detienen la ejecución si falla algún control (horas, predictores, fuga de información o MAE recalculado desde el CSV).

**Reproducción previa.** El 25 de noviembre de 2026 se ejecutó esta versión del cuaderno desde el paquete original en un entorno nuevo del mismo equipo. La diferencia máxima al comparar los dos CSV con los resultados de referencia fue de 0 MW. La tolerancia prevista era de 0,000001 MW. La prueba cubrió únicamente ese equipo y esas versiones.

## Archivos de resultados

`results/predicciones_2017.csv`: una fila por hora objetivo evaluada.

| Columna | Significado |
| --- | --- |
| `hora_objetivo_utc` | Hora cuya demanda se pronostica (UTC). |
| `hora_madrid` | La misma hora en `Europe/Madrid`. |
| `emision_utc` | Hora en que se emite el pronóstico: 24 horas antes. Para `operador` no aplica. |
| `demanda_real_MW` | Demanda observada, en MW. |
| `pred_MW_<metodo>` | Pronóstico de cada método, en MW. |
| `error_abs_MW_<metodo>` | Valor absoluto de pronóstico menos demanda observada, en MW. |

`results/metricas_2017.csv`: `metodo`, `horas` (cantidad evaluada), `MAE_MW` (media de los errores absolutos, en MW) y `reduccion_vs_diaria_pct` = 100 × (MAE diario − MAE del método) / MAE diario, en %.

## Supuestos y límites

- La demanda y el clima de la hora *t* se suponen disponibles al emitir en *t*; no se midió el retraso real de publicación.
- La demanda ausente no se imputa. El estimador admite predictores nulos.
- El clima es el promedio simple de cinco ciudades. Los valores anómalos de viento y humedad se informan y no se corrigen.
- El calendario no incluye festivos.
