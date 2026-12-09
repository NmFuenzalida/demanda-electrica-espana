"""Pruebas reproducibles del prototipo después de ejecutar todo."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from ejecutar import FESTIVOS, RESULTADOS, leer_congelado
from src.demanda import H, ZONA, cargar_festivos, construir_variables, integrar_datos, particion


def probar(tabla, control, festivos, predicciones):
    """Prepara las 18 comprobaciones que se ejecutan tras reproducir los resultados."""

    def carga():
        """PI-01: comprueba la grilla de energía y las cinco ciudades por hora."""
        assert len(tabla) == 35064
        assert tabla.index.is_monotonic_increasing and tabla.index.is_unique
        assert control["Horas sin fila | horas repetidas"] == "0 | 0"
        assert control["Filas de clima sin repetidas (5 por hora)"] == len(tabla) * 5

    def utc():
        """PI-02: comprueba la secuencia UTC y los días locales de 23 y 25 horas."""
        assert str(tabla.index.tz) == "UTC" and tabla.index.is_unique
        assert (tabla.index[1:] - tabla.index[:-1] == pd.Timedelta(hours=1)).all()
        local = tabla.index.tz_convert(ZONA)
        dias = pd.Series(1, index=local).resample("D").size()
        for _, anio in dias.groupby(dias.index.year):
            assert anio.eq(23).sum() == anio.eq(25).sum() == 1

    def variables():
        """PI-03: verifica el número de predictores y las banderas del calendario."""
        X, versiones = construir_variables(tabla, festivos)
        assert {version: len(cols) for version, cols in versiones.items()} == {
            "V1": 30, "V2": 33, "V2F": 37, "V3": 39,
        }
        fechas = {
            "2017-04-13": (0, 1, 1, 0), "2017-04-14": (1, 0, 0, 0),
            "2017-04-15": (0, 0, 0, 1), "2018-12-08": (1, 0, 0, 0),
            "2018-12-31": (0, 0, 0, 0),
        }
        for dia, esperado in fechas.items():
            assert (X.tz_convert(ZONA).loc[dia, versiones["V2F"][-4:]].to_numpy() == esperado).all()

    def sin_fuga():
        """PI-04: verifica la disponibilidad de predictores y etiquetas al emitir."""
        X, _ = construir_variables(tabla, festivos)
        horas = [
            "2017-01-01T00:00+01:00", "2017-03-26T03:00+02:00", "2017-10-29T02:00+01:00",
            "2018-01-01T00:00+01:00", "2018-03-25T03:00+02:00", "2018-10-28T02:00+01:00",
        ]
        for texto in horas:
            objetivo = pd.Timestamp(texto).tz_convert("UTC")
            visible = tabla.copy()
            visible.loc[visible.index > objetivo - H] = np.nan
            X_visible, _ = construir_variables(visible, festivos)
            pd.testing.assert_series_equal(X.loc[objetivo], X_visible.loc[objetivo])
        for anio in (2017, 2018):
            ajuste, prueba, _, primera = particion(tabla, anio)
            assert tabla.index[ajuste].max() <= primera == tabla.index[prueba][0] - H
            assert tabla.index[ajuste].tz_convert(ZONA).year.max() == anio - 1

    def horizonte():
        """PI-05: comprueba las 24 horas transcurridas entre emisión y objetivo."""
        for pred in predicciones.values():
            objetivo = pd.to_datetime(pred["hora_objetivo_utc"], utc=True)
            emision = pd.to_datetime(pred["emision_utc"], utc=True)
            assert objetivo.sub(emision).eq(H).all()

    def metricas():
        """PI-06: coteja los errores y los MAE guardados sobre las horas comunes."""
        for anio, pred in predicciones.items():
            m = pd.read_csv(RESULTADOS / f"metricas_{anio}.csv", index_col="metodo")
            f, antes = pred["demanda_real_MW"], pred.filter(like="pred_MW_")
            comunes = f.notna() & antes.notna().all(axis=1)
            assert comunes.sum() == int(m["horas"].iloc[0]) and m["horas"].nunique() == 1
            for metodo, fila in m.iterrows():
                muestra = pred[f"pred_MW_{metodo}"].sub(f).abs().where(comunes)
                pd.testing.assert_series_equal(muestra, pred[f"error_abs_MW_{metodo}"], check_names=False,
                                               atol=1e-6, rtol=0)
                assert abs(muestra.mean() - fila["MAE_MW"]) <= 1e-6

    def regresion():
        """PR-01: coteja los MAE de V1, V2 y V3 con la referencia de S8."""
        s8 = pd.read_csv(RAIZ / "tests/metricas_s8_2017.csv", index_col="metodo")
        actual = pd.read_csv(RESULTADOS / "metricas_2017.csv", index_col="metodo")
        assert np.allclose(actual.loc[["V1", "V2", "V3"], "MAE_MW"],
                           s8.loc[["V1", "V2", "V3"], "MAE_MW"], rtol=0, atol=1e-6)

    def robustez(caso, mensaje):
        """RB-01 a RB-04: comprueba el rechazo explícito de entradas incompletas o duplicadas."""
        with TemporaryDirectory() as temp:
            ruta = Path(temp)
            if caso != "archivo":
                horas = pd.date_range("2015-01-01", "2017-12-31 23:00", freq="h", tz=ZONA)
                datos = pd.DataFrame({"time": horas.astype(str), "total load actual": 100,
                                      "total load forecast": 110})
                if caso == "hora":
                    datos = datos.iloc[1:]
                elif caso == "duplicada":
                    datos = pd.concat([datos.iloc[:1], datos])
                elif caso == "columna":
                    datos = datos.drop(columns="total load actual")
                datos.to_csv(ruta / "energy_dataset.csv", index=False)
            try:
                integrar_datos(ruta)
            except ValueError as error:
                assert mensaje in str(error), str(error)
            else:
                raise AssertionError("La entrada incorrecta pasó el control.")

    def producto():
        """PR-02: verifica las bandas, la cobertura, las puntas y las alertas."""
        pred = predicciones[2018]
        assert pred["p10_MW"].le(pred["p90_MW"]).all()
        por_dia = pred.groupby(pred["hora_madrid"].str.slice(0, 10))
        assert por_dia["alerta"].sum().le(1).all() and por_dia["punta_prevista"].sum().eq(1).all()
        assert pred.loc[pred["alerta"], "punta_prevista"].all()
        dias = pd.read_csv(RESULTADOS / "alertas_2018.csv")
        assert len(dias) == 365 and dias["hora_punta_madrid"].between(0, 23).all()
        resumen = pd.read_csv(RESULTADOS / "resumen_alertas_2018.csv").iloc[0]
        y = tabla.loc[tabla.index.tz_convert(ZONA).year == 2017, "demanda_MW"]
        assert abs(y.quantile(.9) - resumen["umbral_MW"]) <= 1e-6
        assert dias["alerta"].equals(dias["maximo_previsto_MW"].gt(resumen["umbral_MW"]))
        horas = pd.read_csv(RESULTADOS / "cobertura_2018.csv", index_col="hora_madrid")
        cubre = pred.loc[pred["demanda_real_MW"].notna()]
        observadas = cubre["demanda_real_MW"].between(cubre["p10_MW"], cubre["p90_MW"])
        assert len(cubre) == horas.loc["total", "horas"]
        assert abs(observadas.mean() - horas.loc["total", "cobertura"]) <= 1e-9

    def visor(fecha, horas, incompleto=False, guardar_log=False):
        """ES-01 a ES-05: verifica la salida y las exportaciones del visor en seis días."""
        inicio = perf_counter()
        corrida = subprocess.run([sys.executable, "-X", "utf8", "ejecutar.py", "dia", fecha],
                                 cwd=RAIZ, capture_output=True, encoding="utf-8")
        duraciones.append(perf_counter() - inicio)
        if guardar_log:
            (RESULTADOS / "log_visor.txt").write_text(corrida.stdout + corrida.stderr, encoding="utf-8")
        assert corrida.returncode == 0, corrida.stderr
        assert f"{horas} horas" in corrida.stdout
        assert ("Día incompleto" in corrida.stdout) == incompleto
        diario = pd.read_csv(RESULTADOS / "dias" / f"{fecha}.csv")
        assert len(diario) == horas and diario["punta_prevista"].sum() == 1
        assert (RAIZ / "figures" / "dias" / f"{fecha}.png").read_bytes().startswith(b"\x89PNG")

    def rendimiento():
        """RE-01: comprueba el tiempo registrado de todo y el límite del visor."""
        tiempos = pd.read_csv(RESULTADOS / "tiempos.csv")
        total = tiempos.loc[tiempos["detalle"].eq("todo"), "segundos"].iloc[-1]
        assert total > 0 and max(duraciones) < 5, duraciones
        return f"todo {total:.2f} s, visor máximo {max(duraciones):.2f} s"

    incompleto = predicciones[2018].loc[
        predicciones[2018]["demanda_real_MW"].isna(), "hora_madrid"].iat[0][:10]
    duraciones = []
    return [
        ("PI-01 Carga", carga), ("PI-02 UTC", utc), ("PI-03 Variables", variables),
        ("PI-04 Sin fuga", sin_fuga), ("PI-05 Horizonte", horizonte), ("PI-06 Métricas", metricas),
        ("PR-01 Regresión S8", regresion), ("PR-02 Producto", producto),
        ("ES-01 Laboral", lambda: visor("2018-01-10", 24, guardar_log=True)),
        ("ES-02 Fin de semana", lambda: visor("2018-01-13", 24)),
        ("ES-03 Festivo nacional", lambda: visor("2018-10-12", 24)),
        ("ES-04 Demanda incompleta", lambda: visor(incompleto, 24, incompleto=True)),
        ("ES-05 Cambios de hora", lambda: (visor("2018-03-25", 23), visor("2018-10-28", 25))),
        ("RB-01 Hora ausente", lambda: robustez("hora", "1 horas ausentes")),
        ("RB-02 Hora duplicada", lambda: robustez("duplicada", "1 duplicadas")),
        ("RB-03 Archivo ausente", lambda: robustez("archivo", "Falta el archivo")),
        ("RB-04 Columna ausente", lambda: robustez("columna", "total load actual")),
        ("RE-01 Rendimiento", rendimiento),
    ]


def main():
    """Ejecuta las pruebas y registra su estado y duración en consola y en el log."""
    if not __debug__:
        raise SystemExit("Ejecuta las pruebas sin -O para activar los assert.")
    fallas = 0
    with (RESULTADOS / "log_pruebas.txt").open("w", encoding="utf-8") as log:
        tabla, control = integrar_datos(RAIZ / "data/raw", anio_final=2018)
        leer_congelado()
        festivos = cargar_festivos(FESTIVOS)
        pred = {anio: pd.read_csv(RESULTADOS / f"predicciones_{anio}.csv", float_precision="round_trip")
                for anio in (2017, 2018)}
        for nombre, prueba in probar(tabla, control, festivos, pred):
            inicio = perf_counter()
            try:
                detalle = prueba()
                linea = f"{nombre} | PASA | {perf_counter() - inicio:.2f} s"
                if isinstance(detalle, str):
                    linea += f" | {detalle}"
            except Exception:
                fallas += 1
                linea = f"{nombre} | FALLA | {perf_counter() - inicio:.2f} s\n{traceback.format_exc()}"
            print(linea)
            print(linea, file=log)
        resumen = f"{18 - fallas}/18 pruebas pasaron."
        print(resumen)
        print(resumen, file=log)
    return int(fallas > 0)


if __name__ == "__main__":
    raise SystemExit(main())
