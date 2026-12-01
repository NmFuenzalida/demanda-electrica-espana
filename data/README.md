# Datos horarios de España

Los dos CSV de `raw/` son las copias originales de la versión 1 de *Hourly energy demand generation and weather*, publicada por Kolasniwash (usuario `nicholasjhana`) en 2019. La ficha del conjunto declara **CC0: Public Domain**. El autor atribuye los registros eléctricos a ENTSO-E, los precios de liquidación a Red Eléctrica de España y los datos meteorológicos a OpenWeather. La actividad usa demanda observada y pronóstico del operador, ambos en MW, junto con el clima de cinco ciudades. [Ficha original del conjunto de datos](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather)

Los originales cubren **2015–2018**. La validación de Semana 8 se acota a 2015–2017 según el calendario local de Madrid. Las dos fuentes se alinean en UTC para que una anticipación de 24 horas corresponda a 24 horas transcurridas, incluidos los cambios de horario.

| Archivo incluido | Clave temporal en el original | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [energy_dataset.csv](raw/energy_dataset.csv) | `time` | 6.273.009 | `14cd13e020d87af0ab49db8e0f1e4d308320ec5b8d2dec23bab4d27c75c7733a` |
| [weather_features.csv](raw/weather_features.csv) | `dt_iso` y `city_name` | 19.918.887 | `3566c3c21179d4fc6691eec6d37a6cfe8fe6a4d9e097f95e4fda4a29dc683b18` |

Los hashes se calcularon sobre los bytes originales. En PowerShell se pueden comprobar desde la raíz del proyecto con `Get-FileHash -Algorithm SHA256 data/raw/*.csv`.
