# Pronóstico horario de demanda eléctrica en España

**Nicolás Morales · IDA300 · Sumativa 5**

El prototipo estima la demanda con 24 horas de anticipación. Para cualquier día de 2018 permite comparar el pronóstico con la demanda observada, consultar el error absoluto medio (MAE) y exportar la curva y los datos horarios. El informe presenta los ajustes del modelo, los resultados y la declaración de autoría. [Informe de optimización (PDF)](docs/INFORME_OPTIMIZACION.pdf).

## Ejecutar el prototipo

Extrae el ZIP y abre PowerShell dentro de `demanda-electrica-espana`, donde está `ejecutar.py`. Se probó con Python 3.13.12 de 64 bits en Windows. Los datos están incluidos. La instalación inicial requiere internet.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python ejecutar.py todo
.venv\Scripts\python tests/test_integracion.py
.venv\Scripts\python ejecutar.py dia 2018-01-29
```

Para la demostración puedes ejecutar directamente el último comando después de instalar las dependencias. El 29 de enero el visor muestra una alerta y una punta prevista y observada a las 20:00, hora de Madrid. Cambia la fecha a `2018-06-11` para ver cómo trata una observación ausente o a `2018-10-28` para ver las 25 horas del cambio de horario. [Gráfico del 29 de enero](figures/dias/2018-01-29.png).

## Cómo se conectan los módulos

| Comando de `ejecutar.py` | Qué llama y qué produce |
| --- | --- |
| `validar` y `congelar` | En el desarrollo inicial, `src/demanda.py` integró las fuentes en UTC, construyó variables y comparó modelos en 2017. `congelar` registró la configuración elegida en `config_final.json`. |
| `evaluar` y `todo` | Usan las funciones de pronóstico, evaluación y alertas de `src/demanda.py`. `evaluar` protege la prueba oficial ya realizada. Usa `todo` para reproducir las predicciones, métricas y tiempos en `results/` con la configuración incluida. |
| `dia AAAA-MM-DD` | Lee `results/predicciones_2018.csv`, calcula el MAE del día y guarda el gráfico en `figures/dias/` y el CSV horario en `results/dias/`. |

## Resultados y fuentes

En 2018 el modelo redujo el MAE un 39,43 % frente a la persistencia diaria. El operador sirve como referencia externa y se desconoce qué información tenía al emitir su pronóstico. En etapas anteriores hubo exploraciones de 2018. La prueba oficial usó la configuración elegida en 2017. [Métricas de 2018](results/metricas_2018.csv) · [Pruebas finales](results/log_pruebas.txt).

Los registros de demanda y clima de 2015–2018 proceden del conjunto de Kolasniwash, publicado con licencia CC0. El calendario está basado en datos de la Agencia Estatal Boletín Oficial del Estado. El CSV identifica la resolución de cada fecha. [Datos horarios](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather) · [Calendario de festivos](data/festivos_es.csv) · [Condiciones de reutilización del BOE](https://www.boe.es/informacion/aviso_legal/index.php?lang=es).

## Autoría y uso de IA generativa

Realicé la mayor parte de este proyecto. Utilicé IA generativa como apoyo para escribir y revisar código, ejecutar pruebas y preparar la documentación. Asumo la responsabilidad por la revisión y aprobación final de la entrega.
