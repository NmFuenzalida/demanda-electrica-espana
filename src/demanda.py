"""Datos, pronóstico a 24 horas y métricas de demanda eléctrica de España (IDA300)."""
from pathlib import Path
from time import perf_counter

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
def leer_csv(carpeta, archivo, columnas):
    """Lee las columnas requeridas e identifica el archivo si falta algún dato de entrada."""
    try:
        return pd.read_csv(carpeta / archivo, usecols=columnas)
    except FileNotFoundError as error:
        raise ValueError(f"Falta el archivo {archivo}.") from error
    except ValueError as error:
        raise ValueError(f"{archivo}: no se pudieron leer las columnas {', '.join(columnas)}. {error}") from error


def integrar_datos(carpeta, anio_final=2017):
    """Devuelve una fila por hora desde 2015 hasta el año indicado y sus controles."""
    carpeta = Path(carpeta)
    if anio_final not in (2017, 2018):
        raise ValueError("El año final debe ser 2017 o 2018.")
    horas = pd.date_range("2015-01-01 00:00", f"{anio_final}-12-31 23:00", freq="h", tz=ZONA)
    horas = horas.tz_convert("UTC").rename("hora_utc")

    energia = leer_csv(carpeta, "energy_dataset.csv", ["time", "total load actual", "total load forecast"])
    energia.index = pd.to_datetime(energia.pop("time"), utc=True).rename("hora_utc")
    energia = energia[energia.index.isin(horas)].rename(
        columns={"total load actual": "demanda_MW", "total load forecast": "operador_MW"})
    sin_fila = horas.difference(energia.index)       # hora ausente: no existe la fila
    repetidas = energia.index.duplicated().sum()
    if len(sin_fila) or repetidas:
        raise ValueError(f"energy_dataset.csv: {len(sin_fila)} horas ausentes y {repetidas} duplicadas.")
    if not energia.index.is_monotonic_increasing:
        raise ValueError("energy_dataset.csv: las horas deben estar en orden cronológico.")

    clima = leer_csv(carpeta, "weather_features.csv", ["dt_iso", "city_name", *CLIMA])
    clima["hora_utc"] = pd.to_datetime(clima.pop("dt_iso"), utc=True)
    clima["city_name"] = clima["city_name"].str.strip()      # viene como " Barcelona"
    clima = clima[clima["hora_utc"].isin(horas)]
    clave = ["hora_utc", "city_name"]
    # Repetidos ciudad-hora: se conserva la primera fila. No cambia ningún valor usado,
    # porque las repeticiones traen idénticas las tres variables (se comprueba):
    if not (clima.groupby(clave)[CLIMA].nunique() == 1).all().all():
        raise ValueError("weather_features.csv: hay datos de clima nulos o distintos para una misma ciudad y hora.")
    unicas = clima.drop_duplicates(clave)
    por_hora = unicas.groupby("hora_utc")["city_name"].nunique().reindex(horas, fill_value=0)
    if not por_hora.eq(5).all():
        raise ValueError("weather_features.csv: se requieren 5 ciudades por hora en todo el período.")
    clima_hora = unicas.groupby("hora_utc")[CLIMA].mean()    # promedio simple

    tabla = energia.join(clima_hora, validate="one_to_one")
    if len(tabla) != len(energia) or not tabla[CLIMA].notna().all().all():
        raise ValueError("La unión de energía y clima perdió horas o contiene valores de clima nulos.")

    nulas = tabla["demanda_MW"].isna()      # la fila existe, pero no trae demanda
    anios = nulas.groupby(tabla.index.tz_convert(ZONA).year).sum()
    control = {
        f"Horas esperadas 2015-{anio_final} (Madrid)": len(horas),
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
def cargar_festivos(ruta):
    """Lee las fechas de Madrid y el ámbito del calendario aprobado."""
    ruta = Path(ruta)
    festivos = leer_csv(ruta.parent, ruta.name, ["fecha", "nombre", "ambito", "fuente"])
    fechas = pd.to_datetime(festivos["fecha"], format="%Y-%m-%d", errors="coerce")
    if fechas.isna().any() or fechas.duplicated().any():
        raise ValueError(f"{ruta.name}: se requieren fechas válidas y únicas.")
    if festivos.empty or not festivos["ambito"].isin(["nacional", "parcial"]).all():
        raise ValueError(f"{ruta.name}: el calendario debe contener festivos nacionales o parciales.")
    return festivos.assign(fecha=fechas)


def construir_variables(tabla, festivos=None):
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
    v3 = list(X.columns)
    if festivos is None:
        return X, {"V1": v1, "V2": v2, "V3": v3}

    # Se comparan fechas civiles de Madrid. Un cambio de hora no desplaza la víspera.
    fechas = local.tz_localize(None).normalize()
    nacionales = festivos.loc[festivos["ambito"].eq("nacional"), "fecha"]
    parciales = festivos.loc[festivos["ambito"].eq("parcial"), "fecha"]
    un_dia = pd.Timedelta(days=1)
    banderas = {
        "festivo_nacional": fechas.isin(nacionales),
        "festivo_parcial": fechas.isin(parciales),
        "vispera_festivo": fechas.isin(nacionales - un_dia),
        "post_festivo": fechas.isin(nacionales + un_dia),
    }
    for nombre, bandera in banderas.items():
        X[nombre] = bandera.astype("int8")
    return X, {"V1": v1, "V2": v2, "V2F": [*v2, *banderas], "V3": v3}


def particion(tabla, anio=2017):
    """Horas evaluables del año y etiquetas ya observadas al emitir la primera."""
    if anio not in (2017, 2018):
        raise ValueError("El año de evaluación debe ser 2017 o 2018.")
    y, anios = tabla["demanda_MW"], tabla.index.tz_convert(ZONA).year
    valida = ((anios == anio) & y.notna() & y.shift(24).notna() & y.shift(168).notna()
              & tabla["operador_MW"].notna())
    if not valida.any():
        raise ValueError(f"No hay horas evaluables en {anio}.")
    primera_emision = tabla.index[valida][0] - H
    etiquetas = (anios < anio) & y.notna()       # nunca se imputa la demanda
    entrena = etiquetas & (tabla.index <= primera_emision)
    return entrena, valida, etiquetas, primera_emision


def pronosticar(X, y, versiones, filas_ajuste, filas_pronostico, parametros=PARAMETROS, tiempos=None):
    """Ajusta un modelo por versión y devuelve sus pronósticos en MW."""
    pred = pd.DataFrame(index=X.index[filas_pronostico])
    for nombre, columnas in versiones.items():
        modelo = HistGradientBoostingRegressor(**parametros)  # admite predictores nulos
        inicio = perf_counter()
        modelo.fit(X.loc[filas_ajuste, columnas], y[filas_ajuste])
        ajustado = perf_counter()
        pred[nombre] = modelo.predict(X.loc[filas_pronostico, columnas])
        if tiempos is not None:
            tiempos.extend([
                ("ajuste", nombre, ajustado - inicio),
                ("prediccion", nombre, perf_counter() - ajustado),
            ])
    return pred


# --- Fragmento 3: medir el error del pronóstico -------------------------------
def evaluar(tabla, pred, mascara=None):
    """Compara todos los métodos con la demanda observada en las mismas horas."""
    y = tabla["demanda_MW"]
    comparacion = pd.DataFrame({
        "persist_diaria": y.shift(24),            # repite la demanda de h-24
        "persist_semanal": y.shift(168),          # repite la demanda de h-168
    }).loc[pred.index].join(pred)
    comparacion["operador"] = tabla["operador_MW"]   # referencia externa, no es entrada
    real = y.loc[pred.index]
    errores = comparacion.sub(real, axis=0).abs()    # |pronóstico - real|, en MW
    comunes = errores if mascara is None else errores.loc[mascara.loc[pred.index]]
    if comunes.empty or not comunes.notna().all().all():
        raise ValueError("Todos los métodos deben tener demanda observada y pronóstico en las mismas horas.")

    # Conservamos las 23, 24 o 25 filas de cada día. El error se publica en las horas comunes.
    errores.loc[~errores.index.isin(comunes.index)] = float("nan")
    mae = comunes.mean()
    base = mae["persist_diaria"]
    metricas = pd.DataFrame({
        "horas": comunes.count(),
        "MAE_MW": mae,
        "reduccion_vs_diaria_pct": 100 * (base - mae) / base,
    })
    return real, comparacion, errores, metricas


def mae_por_segmento(errores, festivo_nacional):
    """Agrupa el error de las horas comunes y da prioridad al festivo nacional."""
    local = errores.index.tz_convert(ZONA)
    segmento = pd.Series("laboral", index=errores.index)
    segmento.loc[local.dayofweek >= 5] = "fin_de_semana"
    segmento.loc[festivo_nacional.loc[errores.index].eq(1)] = "festivo_nacional"
    grupos = errores.groupby(segmento, sort=False)
    resumen = grupos.mean()
    resumen.insert(0, "horas", grupos.size())
    return resumen.reindex(["laboral", "fin_de_semana", "festivo_nacional"]).rename_axis("segmento")


def producto(tabla, pred, residuos_2017, umbral):
    """Aplica los cuantiles por hora y contrasta la punta de cada día de Madrid."""
    local = pred.index.tz_convert(ZONA)
    fechas = local.tz_localize(None).normalize().rename("fecha_madrid")
    hora_calibracion = residuos_2017.index.tz_convert(ZONA).hour
    q = residuos_2017.groupby(hora_calibracion).quantile([0.1, 0.9]).unstack()
    q = q.reindex(local.hour)
    bandas = pd.DataFrame({
        "p10_MW": pred.to_numpy() + q[0.1].to_numpy(),
        "p90_MW": pred.to_numpy() + q[0.9].to_numpy(),
    }, index=pred.index)

    real = tabla.loc[pred.index, "demanda_MW"]
    por_dia = real.groupby(fechas)
    grupos_previstos = pred.groupby(fechas)
    pico_real = por_dia.max()
    pico_previsto = grupos_previstos.max()
    hora_prevista = grupos_previstos.idxmax()
    # Si hay empate, idxmax elige la primera hora transcurrida. UTC distingue el cambio de hora.
    hora_real = real.dropna().groupby(fechas[real.notna()]).idxmax().reindex(hora_prevista.index)
    acierto = (hora_prevista - hora_real).abs().le(HORA)
    alertas = pico_previsto.gt(umbral)
    supero = pico_real.gt(umbral)
    medibles = hora_real.notna()
    verdaderas = int((alertas & supero & medibles).sum())
    positivos = int((alertas & medibles).sum())
    episodios = int((supero & medibles).sum())
    dias = pd.DataFrame({
        "horas": grupos_previstos.size(), "horas_observadas": por_dia.count(),
        "hora_prevista_utc": hora_prevista, "hora_real_utc": hora_real,
        "hora_punta_madrid": hora_prevista.dt.tz_convert(ZONA).dt.hour,
        "maximo_previsto_MW": pico_previsto, "maximo_real_MW": pico_real,
        "alerta": alertas, "supero_umbral": supero.where(medibles),
        "acierto_1h": acierto.where(medibles),
    })
    bandas["punta_prevista"] = pred.index.isin(hora_prevista)
    bandas["alerta"] = pred.index.isin(hora_prevista.loc[alertas])

    observable = real.notna() & bandas[["p10_MW", "p90_MW"]].notna().all(axis=1)
    cubre = real.ge(bandas["p10_MW"]) & real.le(bandas["p90_MW"])
    cobertura = cubre.loc[observable].groupby(local.hour[observable]).agg(["size", "mean"])
    cobertura = cobertura.rename(columns={"size": "horas", "mean": "cobertura"})
    cobertura.index = cobertura.index.astype(str)
    cobertura.loc["total"] = [int(observable.sum()), cubre.loc[observable].mean()]
    cobertura["horas"] = cobertura["horas"].astype(int)
    resumen = pd.DataFrame([{
        "umbral_MW": umbral, "dias": len(dias), "dias_con_observaciones": int(medibles.sum()),
        "dias_incompletos": int(dias["horas_observadas"].lt(dias["horas"]).sum()),
        "aciertos_1h": int(acierto.sum()), "tasa_acierto_1h": acierto.loc[medibles].mean(),
        "alertas_evaluables": positivos, "dias_sobre_umbral": episodios, "verdaderos_positivos": verdaderas,
        "precision": verdaderas / positivos if positivos else float("nan"),
        "sensibilidad": verdaderas / episodios if episodios else float("nan"),
    }])
    return bandas, dias, cobertura.rename_axis("hora_madrid"), resumen
