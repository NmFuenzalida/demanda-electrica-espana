"""Datos, pronóstico a 24 horas y métricas de demanda eléctrica de España (IDA300, Semana 8)."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ZONA = "Europe/Madrid"
HORA = pd.Timedelta(hours=1)
H = 24 * HORA                                    # horizonte del pronóstico
CLIMA = ["temp", "humidity", "wind_speed"]       # kelvin, % y m/s
# Mismos parámetros en V1, V2 y V3. Sin parada temprana: esa opción separa al azar
# parte del ajuste para validar, lo que mezcla el orden temporal.
PARAMETROS = {"random_state": 0, "early_stopping": False}


# --- Fragmento 1: integrar demanda y clima por hora ---------------------------
def integrar_datos(carpeta):
    """Devuelve una fila por hora 2015-2017 (año de Madrid, índice UTC) y sus controles."""
    carpeta = Path(carpeta)
    horas = pd.date_range("2015-01-01 00:00", "2017-12-31 23:00", freq="h", tz=ZONA)
    horas = horas.tz_convert("UTC").rename("hora_utc")

    energia = pd.read_csv(carpeta / "energy_dataset.csv",
                          usecols=["time", "total load actual", "total load forecast"])
    energia.index = pd.to_datetime(energia.pop("time"), utc=True).rename("hora_utc")
    energia = energia[energia.index.isin(horas)].rename(
        columns={"total load actual": "demanda_MW", "total load forecast": "operador_MW"})
    sin_fila = horas.difference(energia.index)       # hora ausente: no existe la fila
    repetidas = energia.index.duplicated().sum()
    assert len(sin_fila) == 0 and repetidas == 0 and energia.index.is_monotonic_increasing

    clima = pd.read_csv(carpeta / "weather_features.csv",
                        usecols=["dt_iso", "city_name", *CLIMA])
    clima["hora_utc"] = pd.to_datetime(clima.pop("dt_iso"), utc=True)
    clima["city_name"] = clima["city_name"].str.strip()      # viene como " Barcelona"
    clima = clima[clima["hora_utc"].isin(horas)]
    clave = ["hora_utc", "city_name"]
    # Repetidos ciudad-hora: se conserva la primera fila. No cambia ningún valor usado,
    # porque las repeticiones traen idénticas las tres variables (se comprueba):
    assert (clima.groupby(clave)[CLIMA].nunique() == 1).all().all()
    unicas = clima.drop_duplicates(clave)
    assert (unicas.groupby("hora_utc").size() == 5).all()    # las 5 ciudades siempre
    clima_hora = unicas.groupby("hora_utc")[CLIMA].mean()    # promedio simple

    tabla = energia.join(clima_hora, validate="one_to_one")
    assert len(tabla) == len(energia) and tabla[CLIMA].notna().all().all()

    nulas = tabla["demanda_MW"].isna()      # la fila existe, pero no trae demanda
    anios = nulas.groupby(tabla.index.tz_convert(ZONA).year).sum()
    control = {
        "Horas esperadas 2015-2017 (Madrid)": len(horas),
        "Filas de energía en el período": len(energia),
        "Horas sin fila | horas repetidas": f"{len(sin_fila)} | {repetidas}",
        "Filas con demanda nula": f"{nulas.sum()} "
        f"({', '.join(f'{a}: {n}' for a, n in anios.items())})",
        "Filas de clima ciudad-hora": len(clima),
        "Repetidas ciudad-hora retiradas": len(clima) - len(unicas),
        "Filas de clima sin repetidas (5 por hora)": len(unicas),
        "Horas antes | después de unir": f"{len(energia)} | {len(tabla)}",
        "Sin corregir: viento > 40 m/s | humedad = 0":
        f"{(unicas['wind_speed'] > 40).sum()} | {(unicas['humidity'] == 0).sum()}",
    }
    return tabla, control


# --- Fragmento 2: emitir el pronóstico a 24 horas -----------------------------
def construir_variables(tabla):
    """Cada fila es la hora objetivo h y solo usa datos conocidos en h - 24."""
    y, local = tabla["demanda_MW"], tabla.index.tz_convert(ZONA)
    X = pd.DataFrame(index=tabla.index)
    # V1 (30): demanda de h-24...h-47, de h-72, 96, 120, 144, 168 y media de 24...47
    for k in [*range(24, 48), 72, 96, 120, 144, 168]:
        X[f"y_lag{k}"] = y.shift(k)               # 1 fila = 1 hora (no faltan filas)
    X["y_media24"] = X.iloc[:, :24].mean(axis=1)  # promedia los datos presentes
    v1 = list(X.columns)
    # V2 (33): calendario de la hora objetivo, que se conoce de antemano
    X["hora"], X["dia_semana"], X["mes"] = local.hour, local.dayofweek, local.month
    v2 = list(X.columns)
    # V3 (39): clima observado hasta la emisión (supuesto: disponible en ese instante)
    for c in CLIMA:
        X[f"{c}_lag24"] = tabla[c].shift(24)
    temp24 = pd.concat([tabla["temp"].shift(k) for k in range(24, 48)], axis=1)
    X["temp_media24"] = temp24.mean(axis=1)
    X["temp_min24"], X["temp_max24"] = temp24.min(axis=1), temp24.max(axis=1)
    return X, {"V1": v1, "V2": v2, "V3": list(X.columns)}


def particion(tabla):
    """Horas de 2017 evaluables y filas de ajuste ya observadas al emitir la primera."""
    y, anio = tabla["demanda_MW"], tabla.index.tz_convert(ZONA).year
    valida = ((anio == 2017) & y.notna() & y.shift(24).notna() & y.shift(168).notna()
              & tabla["operador_MW"].notna())
    primera_emision = tabla.index[valida][0] - H
    etiquetas = (anio <= 2016) & y.notna()       # nunca se imputa la demanda
    entrena = etiquetas & (tabla.index <= primera_emision)
    return entrena, valida, etiquetas, primera_emision


def pronosticar(X, y, versiones, filas_ajuste, filas_pronostico, parametros=PARAMETROS):
    """Ajusta un modelo por versión y devuelve sus pronósticos en MW."""
    pred = pd.DataFrame(index=X.index[filas_pronostico])
    for nombre, columnas in versiones.items():
        modelo = HistGradientBoostingRegressor(**parametros)  # admite predictores nulos
        modelo.fit(X.loc[filas_ajuste, columnas], y[filas_ajuste])
        pred[nombre] = modelo.predict(X.loc[filas_pronostico, columnas])
    return pred


# --- Fragmento 3: medir el error del pronóstico -------------------------------
def evaluar(tabla, pred):
    """Compara todos los métodos con la demanda observada en las mismas horas."""
    y = tabla["demanda_MW"]
    comparacion = pd.DataFrame({
        "persist_diaria": y.shift(24),            # repite la demanda de h-24
        "persist_semanal": y.shift(168),          # repite la demanda de h-168
    }).loc[pred.index].join(pred)
    comparacion["operador"] = tabla["operador_MW"]   # referencia externa, no es entrada
    real = y.loc[pred.index]
    errores = comparacion.sub(real, axis=0).abs()    # |pronóstico - real|, en MW
    assert real.notna().all() and errores.notna().all().all()   # misma máscara

    mae = errores.mean()
    base = mae["persist_diaria"]
    metricas = pd.DataFrame({
        "horas": errores.count(),
        "MAE_MW": mae,
        "reduccion_vs_diaria_pct": 100 * (base - mae) / base,
    })
    return real, comparacion, errores, metricas
