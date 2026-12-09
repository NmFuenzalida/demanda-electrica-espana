"""Punto de entrada del pronóstico de demanda eléctrica de IDA300."""
import argparse
from datetime import date, datetime
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import pandas as pd

from src.demanda import (
    H, PARAMETROS, ZONA, cargar_festivos, construir_variables, evaluar,
    integrar_datos, mae_por_segmento, particion, producto, pronosticar,
)

RAIZ = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "results"
FESTIVOS = RAIZ / "data" / "festivos_es.csv"
CANDIDATA = RESULTADOS / "config_candidata.json"
FINAL = RAIZ / "config_final.json"
REGISTRO = RESULTADOS / "registro_congelado.txt"
BASE_S8 = "5674abc763ed50ab5d95b38882dc41e3b04c2ee5"
GRILLA = {"learning_rate": (0.05, 0.1), "max_iter": (100, 300), "max_leaf_nodes": (31, 63)}
PREDETERMINADOS = {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31}


def preparar(anio, tiempos):
    """Integra las fuentes hasta el año indicado y construye los predictores."""
    inicio = perf_counter()
    tabla, _ = integrar_datos(RAIZ / "data" / "raw", anio_final=anio)
    festivos = cargar_festivos(FESTIVOS)
    integrado = perf_counter()
    X, versiones = construir_variables(tabla, festivos)
    tiempos.extend([
        ("integracion", "", integrado - inicio),
        ("variables", "", perf_counter() - integrado),
    ])
    return tabla, X, versiones


def probar_grilla(X, y, version, columnas, ajuste, prueba):
    """Mide el MAE y el tiempo de las ocho combinaciones para la familia elegida."""
    real = y.loc[prueba]
    filas = []
    for valores in product(*GRILLA.values()):
        parametros = dict(zip(GRILLA, valores))
        inicio = perf_counter()
        pred = pronosticar(X, y, {version: columnas}, ajuste, prueba, PARAMETROS | parametros)
        mae = (pred[version] - real).abs().mean()
        filas.append({"version": version, **parametros, "MAE_MW": mae,
                      "segundos": perf_counter() - inicio})
    return pd.DataFrame(filas)


def seleccionar_configuracion(grilla, mae_predeterminado):
    """Elige los parámetros de la candidata según la mejora mínima en 2017."""
    mejor = grilla.loc[grilla["MAE_MW"].idxmin()]
    mejora = (mae_predeterminado - mejor["MAE_MW"]) / mae_predeterminado
    parametros = PREDETERMINADOS.copy()
    mae = mae_predeterminado
    if mejora >= 0.005:
        parametros = {clave: type(valor)(mejor[clave]) for clave, valor in parametros.items()}
        mae = float(mejor["MAE_MW"])
    return {
        "version": mejor["version"],
        "parametros": {**parametros, "early_stopping": PARAMETROS["early_stopping"]},
        "semilla": PARAMETROS["random_state"],
        "MAE_2017_MW": float(mae),
        "sha256_festivos": sha256(FESTIVOS.read_bytes()).hexdigest(),
        "commit_base": BASE_S8,
    }


def tabla_predicciones(real, comparacion, errores):
    """Reúne las horas de emisión y objetivo con las predicciones y sus errores."""
    return pd.DataFrame({
        "hora_madrid": real.index.tz_convert(ZONA),
        "emision_utc": real.index - H,
        "demanda_real_MW": real,
    }, index=real.index).join(comparacion.add_prefix("pred_MW_")).join(
        errores.add_prefix("error_abs_MW_")).rename_axis("hora_objetivo_utc")


def guardar_comparacion(anio, predicciones, metricas, segmentos):
    """Exporta las predicciones y las comparaciones de MAE del año."""
    predicciones.to_csv(RESULTADOS / f"predicciones_{anio}.csv")
    metricas.to_csv(RESULTADOS / f"metricas_{anio}.csv", index_label="metodo")
    segmentos.to_csv(RESULTADOS / f"mae_segmentos_{anio}.csv")


def guardar_tiempos(tiempos, agregar=False):
    """Escribe o añade las mediciones de duración al CSV de tiempos."""
    salida = RESULTADOS / "tiempos.csv"
    existe = agregar and salida.is_file()
    pd.DataFrame(tiempos, columns=["etapa", "detalle", "segundos"]).to_csv(
        salida, index=False, header=not existe, mode="a" if existe else "w")


def validar():
    """Compara las versiones en 2017 y guarda la configuración candidata."""
    if FINAL.exists():
        raise ValueError("La configuración ya está congelada.")
    inicio = perf_counter()
    tiempos = []
    tabla, X, versiones = preparar(2017, tiempos)
    ajuste, prueba, _, _ = particion(tabla, 2017)
    y = tabla["demanda_MW"]
    pred = pronosticar(X, y, versiones, ajuste, prueba, tiempos=tiempos)

    etapa = perf_counter()
    real, comparacion, errores, metricas = evaluar(tabla, pred)
    segmentos = mae_por_segmento(errores, X["festivo_nacional"])
    predicciones = tabla_predicciones(real, comparacion, errores)
    tiempos.append(("evaluacion", "", perf_counter() - etapa))

    # La familia se elige con la ablación por defecto. Solo esa familia entra a la grilla.
    mae = metricas["MAE_MW"]
    version = "V2F" if mae["V2F"] < mae["V2"] else "V2"
    etapa = perf_counter()
    grilla = probar_grilla(X, y, version, versiones[version], ajuste, prueba)
    candidata = seleccionar_configuracion(grilla, mae[version])
    tiempos.append(("grilla", version, perf_counter() - etapa))

    RESULTADOS.mkdir(exist_ok=True)
    guardar_comparacion(2017, predicciones, metricas, segmentos)
    grilla.to_csv(RESULTADOS / "grilla_2017.csv", index=False)
    tiempos.append(("total", "validar", perf_counter() - inicio))
    guardar_tiempos(tiempos)
    CANDIDATA.write_text(json.dumps(candidata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metricas.round(2).to_string())
    print(f"\nCandidata {version}, MAE {candidata['MAE_2017_MW']:.2f} MW. Archivo {CANDIDATA.name}.")


def congelar():
    """Registra la candidata aprobada y su huella antes de evaluar 2018."""
    if not CANDIDATA.is_file():
        raise ValueError("Falta results/config_candidata.json. Ejecuta validar primero.")
    datos = CANDIDATA.read_bytes()
    candidata = json.loads(datos)
    if candidata.get("sha256_festivos") != sha256(FESTIVOS.read_bytes()).hexdigest():
        raise ValueError("El calendario no coincide con la configuración candidata.")
    fecha = datetime.now(ZoneInfo("America/Santiago")).isoformat(timespec="seconds")
    with FINAL.open("xb") as archivo:
        archivo.write(datos)
    with REGISTRO.open("a", encoding="utf-8") as registro:
        registro.write(f"{fecha}  config_final.json  SHA-256 {sha256(datos).hexdigest()}\n")
    print("Configuración congelada en config_final.json.")


def leer_congelado():
    """Lee la configuración congelada y comprueba su huella y la del calendario."""
    if not FINAL.is_file():
        raise ValueError("Falta config_final.json. Se requiere una configuración congelada.")
    datos = FINAL.read_bytes()
    if not REGISTRO.is_file() or sha256(datos).hexdigest() not in REGISTRO.read_text(encoding="utf-8"):
        raise ValueError("La huella de config_final.json no coincide con el registro del congelado.")
    config = json.loads(datos)
    if config["sha256_festivos"] != sha256(FESTIVOS.read_bytes()).hexdigest():
        raise ValueError("La huella del calendario difiere de la configuración congelada.")
    return config


def predecir_congelado(X, y, versiones, ajuste, prueba, config, tiempos):
    """Genera el pronóstico para la familia y los parámetros congelados."""
    parametros = config["parametros"] | {"random_state": config["semilla"]}
    return pronosticar(X, y, {"congelada": versiones[config["version"]]}, ajuste, prueba,
                       parametros, tiempos)["congelada"]


def calibrar(config, tiempos, reproducir):
    """Obtiene los residuos y el umbral de 2017 y, en modo reproducción, exporta la validación."""
    tabla, X, versiones = preparar(2017, tiempos)
    y = tabla["demanda_MW"]
    ajuste, prueba, _, _ = particion(tabla, 2017)
    congelada = predecir_congelado(X, y, versiones, ajuste, prueba, config, tiempos)
    residuos = y.loc[prueba] - congelada
    umbral = y.loc[y.index.tz_convert(ZONA).year == 2017].quantile(0.9)
    if reproducir:
        pred = pronosticar(X, y, versiones, ajuste, prueba, tiempos=tiempos)
        pred["congelada"] = congelada
        etapa = perf_counter()
        real, comparacion, errores, metricas = evaluar(tabla, pred)
        segmentos = mae_por_segmento(errores, X["festivo_nacional"])
        guardar_comparacion(2017, tabla_predicciones(real, comparacion, errores), metricas, segmentos)
        tiempos.append(("evaluacion", "2017", perf_counter() - etapa))
        version = config["version"]
        etapa = perf_counter()
        grilla = probar_grilla(X, y, version, versiones[version], ajuste, prueba)
        grilla.to_csv(RESULTADOS / "grilla_2017.csv", index=False)
        tiempos.append(("grilla", version, perf_counter() - etapa))
        print(f"Validación 2017 reproducida con {int(prueba.sum())} horas comunes.")
        print(metricas.round(2).to_string())
    return residuos, umbral


def evaluar_2018(reproducir=False):
    """Ejecuta la evaluación única de 2018 o reproduce sus salidas con el congelado."""
    config = leer_congelado()
    if not reproducir and (RESULTADOS / "metricas_2018.csv").is_file():
        raise ValueError("La evaluación de 2018 ya está registrada. Usa todo para reproducirla.")
    inicio = perf_counter()
    RESULTADOS.mkdir(exist_ok=True)
    tiempos = []
    residuos, umbral = calibrar(config, tiempos, reproducir)
    desde_2018 = len(tiempos)
    tabla, X, versiones = preparar(2018, tiempos)
    y = tabla["demanda_MW"]
    ajuste, medibles, _, _ = particion(tabla, 2018)
    objetivos = tabla.index.tz_convert(ZONA).year == 2018
    # También se pronostican las horas sin demanda observada. El corte protege la primera de todas.
    ajuste &= tabla.index <= tabla.index[objetivos][0] - H
    pred = pronosticar(X, y, versiones, ajuste, objetivos, tiempos=tiempos)
    pred["congelada"] = predecir_congelado(X, y, versiones, ajuste, objetivos, config, tiempos)

    etapa = perf_counter()
    real, comparacion, errores, metricas = evaluar(tabla, pred, medibles)
    errores_comunes = errores.loc[medibles.loc[errores.index]]
    segmentos = mae_por_segmento(errores_comunes, X["festivo_nacional"])
    por_hora = errores_comunes.groupby(errores_comunes.index.tz_convert(ZONA).hour)
    horario = por_hora.mean().rename_axis("hora_madrid")
    horario.insert(0, "horas", por_hora.size())
    bandas, alertas, cobertura, resumen = producto(tabla, pred["congelada"], residuos, umbral)
    salida = tabla_predicciones(real, comparacion, errores).join(bandas)
    guardar_comparacion(2018, salida, metricas, segmentos)
    horario.to_csv(RESULTADOS / "mae_horas_2018.csv")
    cobertura.to_csv(RESULTADOS / "cobertura_2018.csv")
    alertas.to_csv(RESULTADOS / "alertas_2018.csv")
    resumen.to_csv(RESULTADOS / "resumen_alertas_2018.csv", index=False)
    tiempos.append(("evaluacion", "", perf_counter() - etapa))
    tiempos = [(etapa, f"{2017 if i < desde_2018 else 2018} {detalle}".strip(), segundos)
               for i, (etapa, detalle, segundos) in enumerate(tiempos)]
    duracion = perf_counter() - inicio
    tiempos.append(("total", "todo" if reproducir else "evaluar", duracion))
    guardar_tiempos(tiempos, agregar=not reproducir)
    print("\nEvaluación 2018")
    print(metricas.round(2).to_string())
    print(f"\nCobertura P10–P90 {cobertura.loc['total', 'cobertura']:.2%}.")
    print(f"Tiempo total {duracion:.2f} s.")


def dibujar_dia(tabla, fecha, alerta):
    """Exporta el gráfico diario con banda, persistencia y punta prevista."""
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt

    horas = tabla["hora_madrid"].str.slice(11, 16)
    repetidas = horas.duplicated(keep=False)
    horas = horas.where(~repetidas, horas
                        + " " + tabla["hora_madrid"].str.slice(-6))
    x = range(len(tabla))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.fill_between(x, tabla["p10_MW"], tabla["p90_MW"], color="#b8dce9", label="Banda P10–P90")
    ax.plot(x, tabla["demanda_real_MW"], color="#1a2733", linewidth=2, label="Demanda observada")
    ax.plot(x, tabla["pred_MW_congelada"], color="#176586", linewidth=2, label="Pronóstico V2F")
    ax.plot(x, tabla["pred_MW_persist_diaria"], color="#697581", linestyle="--", label="Persistencia diaria")
    punta = tabla.loc[tabla["punta_prevista"]]
    ax.scatter(punta.index, punta["pred_MW_congelada"], color="#a74720", zorder=4,
               label="Punta con alerta" if alerta else "Punta prevista")
    ticks = [i for i, hora in enumerate(horas) if i % 3 == 0 or len(hora) > 5]
    ax.set(xticks=ticks, xticklabels=horas.iloc[ticks], xlabel="Hora de Madrid", ylabel="Demanda (MW)",
           title=f"Demanda eléctrica de España · {fecha:%d-%m-%Y}")
    if repetidas.any():
        for etiqueta in ax.get_xticklabels():
            etiqueta.set(rotation=45, horizontalalignment="right")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=2, loc="best")
    salida = RAIZ / "figures" / "dias"
    salida.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida / f"{fecha}.png", dpi=150)
    plt.close(fig)


def ver_dia(texto):
    """Muestra el MAE de un día de 2018 y exporta el detalle desde las predicciones guardadas."""
    inicio = perf_counter()
    try:
        fecha = date.fromisoformat(texto)
    except ValueError as error:
        raise ValueError("La fecha debe tener formato AAAA-MM-DD.") from error
    if fecha.isoformat() != texto or fecha.year != 2018:
        raise ValueError("Indica una fecha de 2018 en formato AAAA-MM-DD.")
    salida = RESULTADOS / "predicciones_2018.csv"
    if not salida.is_file():
        raise ValueError("Faltan las predicciones de 2018. Ejecuta todo para generarlas.")
    pred = pd.read_csv(salida)
    tabla = pred.loc[pred["hora_madrid"].str.startswith(texto)].reset_index(drop=True)
    if tabla.empty:
        raise ValueError(f"No hay predicciones para {texto}.")
    errores = tabla.filter(like="error_abs_MW_")
    comunes = int(errores.notna().all(axis=1).sum())
    observadas = int(tabla["demanda_real_MW"].count())
    alerta = bool(tabla["alerta"].any())
    punta = tabla.loc[tabla["punta_prevista"], "hora_madrid"].iloc[0][11:]
    columnas = ["hora_madrid", "demanda_real_MW", "pred_MW_congelada", "p10_MW", "p90_MW",
                "pred_MW_persist_diaria", "punta_prevista", "alerta"]
    print(f"{texto} | Madrid | {len(tabla)} horas, {observadas} observadas, {comunes} comunes para MAE")
    if observadas < len(tabla):
        print("Día incompleto. Se calcula el MAE con las horas comunes disponibles.")
    print(tabla[columnas].round(1).to_string(index=False, na_rep="sin dato"))
    print("\nMAE del día (MW)")
    print(errores.mean().rename(index=lambda nombre: nombre.removeprefix("error_abs_MW_")).round(2)
          .to_string(na_rep="sin horas comunes"))
    print(f"\nPunta prevista {punta} | Alerta {'sí' if alerta else 'no'}")
    dias = RESULTADOS / "dias"
    dias.mkdir(exist_ok=True)
    tabla.to_csv(dias / f"{fecha}.csv", index=False)
    dibujar_dia(tabla, fecha, alerta)
    duracion = perf_counter() - inicio
    guardar_tiempos([("visor", str(fecha), duracion)], agregar=True)
    print(f"CSV y PNG guardados | {duracion:.2f} s")


def main():
    """Interpreta el comando de consola y muestra los errores de entrada o de archivos."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="comando", required=True)
    sub.add_parser("validar", help="selecciona la candidata con 2017")
    sub.add_parser("congelar", help="registra la candidata aprobada")
    sub.add_parser("evaluar", help="ejecuta la evaluación única de 2018 con la configuración congelada")
    sub.add_parser("todo", help="reproduce los resultados con la configuración congelada")
    sub.add_parser("dia", help="consulta un día de 2018").add_argument("fecha")
    args = parser.parse_args()
    try:
        if args.comando == "dia":
            ver_dia(args.fecha)
        elif args.comando == "todo":
            evaluar_2018(reproducir=True)
        else:
            {"validar": validar, "congelar": congelar, "evaluar": evaluar_2018}[args.comando]()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
