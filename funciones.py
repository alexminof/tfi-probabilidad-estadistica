"""
funciones.py
--------------------------------------------------------------------
Trabajo Final Integrador - Probabilidad y Estadistica
Tecnicatura Universitaria en Programacion - UTN F.R. Resistencia

Funciones propias pedidas en las Partes 1 a 5 del TFI.

Convenciones del trabajo:
  * La base limpia se trata como una poblacion finita conocida,
    por lo tanto toda medida de dispersion usa ddof = 0.
  * Toda extraccion aleatoria recibe un numpy.random.Generator
    construido con una semilla fija (para reproducibilidad).
  * Donde el TFI pide "implementar la formula", la funcion se
    escribe con sum/len/sorted/math y luego se compara contra
    pandas, numpy o scipy.
--------------------------------------------------------------------
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "CODIGOS_NO_RESPUESTA",
    "media",
    "varianza_pob",
    "desvio_pob",
    "mediana",
    "moda",
    "cuantil",
    "coef_variacion",
    "convertir_codigos_no_respuesta",
    "preparar",
    "tabla_frecuencias_cualitativa",
    "tabla_frecuencias_discreta",
    "intervalos_sturges",
    "tabla_frecuencias_agrupada",
    "regla_tukey",
    "bayes",
    "probabilidad_total",
    "pmf_binomial",
    "pmf_hipergeometrica",
    "pmf_poisson",
    "pmf_empirica",
    "fda_empirica",
    "esperanza_pmf",
    "varianza_pmf",
]


# =====================================================================
# PARTE 1 - PREPARACION DE DATOS
# =====================================================================

# Codigos con los que muchas bases codifican la no respuesta.
CODIGOS_NO_RESPUESTA = (-9, -1, 99, 999)

# Columnas donde esos codigos pueden aparecer realmente como no respuesta.
# PassengerId se excluye a proposito: contiene el valor 99 como identificador
# legitimo y convertirlo destruiria un registro.
COLUMNAS_CON_CODIGOS = ("Age", "Fare", "SibSp", "Parch")


def convertir_codigos_no_respuesta(df, codigos=None, columnas=None):
    """Reemplaza los codigos de no respuesta por NaN.

    Devuelve (df_convertido, reporte) donde reporte es un DataFrame con
    la cantidad de celdas convertidas por columna.
    """
    codigos = list(CODIGOS_NO_RESPUESTA if codigos is None else codigos)
    salida = df.copy()
    if columnas is None:
        columnas = salida.select_dtypes(include="number").columns
    filas = []
    for col in columnas:
        antes = salida[col].isna().sum()
        if salida[col].isin(codigos).any():
            salida[col] = salida[col].replace({c: np.nan for c in codigos})
        despues = salida[col].isna().sum()
        filas.append({"columna": col, "convertidos": int(despues - antes)})
    return salida, pd.DataFrame(filas)


def preparar(df):
    """Aplica todos los filtros y devuelve la poblacion limpia ``df_pob``.

    Decisiones documentadas (se justifican en el informe):
      1. Los codigos -9, -1, 99 y 999 se convierten en NaN antes de calcular.
      2. Se elimina ``Cabin`` (78,2 % de faltantes: no permite ningun uso serio).
      3. Se elimina ``Name`` (dato personal identificable, no es una variable).
      4. ``Age`` (20,6 % de faltantes) se imputa con la mediana de su celda
         Pclass x Sex y se marca en la columna ``age_imputada``.
      5. ``Fare`` tiene un unico faltante: se imputa con la mediana de su clase.
      6. ``PassengerId`` pasa a ser el indice (es un codigo, no una variable).
      7. Se derivan ``familiares_a_bordo``, ``w_grupo`` y ``o_3``.
    """
    limpio = df.copy()

    # (1) codigos de no respuesta -> NaN (solo en columnas de medicion)
    limpio, _ = convertir_codigos_no_respuesta(limpio, columnas=list(COLUMNAS_CON_CODIGOS))

    # (2) tipos estadisticos
    limpio["Survived"] = limpio["Survived"].astype(int).astype(bool)
    limpio["Pclass"] = pd.Categorical(limpio["Pclass"], categories=[1, 2, 3], ordered=True)
    limpio["Sex"] = limpio["Sex"].astype("category")
    limpio["Embarked"] = limpio["Embarked"].astype("category")
    limpio["Ticket"] = limpio["Ticket"].astype("category")

    # (3) imputacion de Age con marca
    limpio["age_imputada"] = limpio["Age"].isna()
    mediana_edad = limpio.groupby(["Pclass", "Sex"], observed=True)["Age"].median()
    limpio["Age"] = limpio.apply(
        lambda fila: mediana_edad.loc[(fila["Pclass"], fila["Sex"])]
        if pd.isna(fila["Age"])
        else fila["Age"],
        axis=1,
    ).astype(float)

    # (4) imputacion de Fare
    mediana_tarifa = limpio.groupby("Pclass", observed=True)["Fare"].median()
    limpio["Fare"] = limpio.apply(
        lambda fila: mediana_tarifa.loc[fila["Pclass"]] if pd.isna(fila["Fare"]) else fila["Fare"],
        axis=1,
    ).astype(float)

    # (5) columnas descartadas
    limpio = limpio.drop(columns=["Cabin", "Name"])

    # (6) variables derivadas
    limpio["familiares_a_bordo"] = (limpio["SibSp"] + limpio["Parch"]).astype(int)

    tope = int(limpio["familiares_a_bordo"].max())
    limpio["w_grupo"] = pd.cut(
        limpio["familiares_a_bordo"],
        bins=[-1, 0, 2, 4, max(tope, 5)],
        labels=["0", "1-2", "3-4", "5+"],
        ordered=True,
    )
    limpio["o_3"] = pd.Categorical(
        limpio["Pclass"].astype(int), categories=[1, 2, 3], ordered=True
    )

    # (7) indice
    limpio["PassengerId"] = limpio["PassengerId"].astype(np.int64)
    limpio = limpio.set_index("PassengerId")

    # ---- validaciones ----
    roles = ["Fare", "Sex", "Pclass", "Survived", "familiares_a_bordo", "Ticket"]
    assert limpio[roles].isna().sum().sum() == 0, "Una variable de rol quedo con vacios."
    assert limpio.index.is_unique and limpio.index.notna().all(), "El indice debe ser unico y sin vacios."
    assert limpio.index.dtype == np.int64, "El indice PassengerId debe ser entero."
    assert (limpio["Fare"] >= 0).all(), "Fare no puede ser negativa."
    assert set(limpio["Survived"].unique()) <= {True, False}, "Survived debe ser booleano."
    assert len(limpio) >= 400, "La poblacion quedo demasiado chica."
    proporciones = limpio["Survived"].mean()
    assert 0.02 <= proporciones <= 0.50, "La proporcion del evento B queda fuera de [2 %, 50 %]."

    return limpio


# =====================================================================
# PARTE 2 - MEDIDAS RESUMEN (implementacion propia)
# =====================================================================

def media(x):
    """Media aritmetica: suma de los valores dividida la cantidad."""
    datos = [float(v) for v in x]
    if not datos:
        raise ValueError("La serie esta vacia.")
    return sum(datos) / len(datos)


def varianza_pob(x):
    """Varianza poblacional (ddof = 0): promedio de las desviaciones al cuadrado."""
    datos = [float(v) for v in x]
    if not datos:
        raise ValueError("La serie esta vacia.")
    m = sum(datos) / len(datos)
    return sum((v - m) ** 2 for v in datos) / len(datos)


def desvio_pob(x):
    """Desvio estandar poblacional: raiz de la varianza con ddof = 0."""
    return math.sqrt(varianza_pob(x))


def mediana(x):
    """Mediana: valor central, o promedio de los dos centrales si n es par."""
    datos = sorted(float(v) for v in x)
    n = len(datos)
    if n == 0:
        raise ValueError("La serie esta vacia.")
    mitad = n // 2
    if n % 2 == 1:
        return datos[mitad]
    return (datos[mitad - 1] + datos[mitad]) / 2.0


def moda(x):
    """Moda. Devuelve la lista de valores con frecuencia maxima."""
    datos = [float(v) for v in x]
    if not datos:
        raise ValueError("La serie esta vacia.")
    conteo = {}
    for v in datos:
        conteo[v] = conteo.get(v, 0) + 1
    maxima = max(conteo.values())
    return sorted(v for v, c in conteo.items() if c == maxima)


def cuantil(x, p):
    """Cuantil con interpolacion lineal (mismo criterio que numpy.quantile)."""
    if not 0 <= p <= 1:
        raise ValueError("p debe estar entre 0 y 1.")
    datos = sorted(float(v) for v in x)
    n = len(datos)
    if n == 0:
        raise ValueError("La serie esta vacia.")
    if n == 1:
        return datos[0]
    posicion = p * (n - 1)
    inferior = int(math.floor(posicion))
    superior = int(math.ceil(posicion))
    if inferior == superior:
        return datos[inferior]
    resto = posicion - inferior
    return datos[inferior] + resto * (datos[superior] - datos[inferior])


def coef_variacion(x):
    """Coeficiente de variacion poblacional, en porcentaje."""
    m = media(x)
    if m == 0:
        raise ValueError("La media es cero: el coeficiente de variacion no esta definido.")
    return desvio_pob(x) / m * 100.0


# =====================================================================
# PARTE 2 - TABLAS DE FRECUENCIAS
# =====================================================================

def tabla_frecuencias_cualitativa(serie_ordinal):
    """Tabla de frecuencias respetando el orden de la escala.

    Devuelve absolutas, relativas, porcentajes y acumuladas.
    """
    conteo = serie_ordinal.value_counts(sort=False)
    if hasattr(serie_ordinal.dtype, "categories"):
        conteo = conteo.reindex(serie_ordinal.dtype.categories, fill_value=0)
    else:
        conteo = conteo.sort_index()
    n = int(conteo.sum())
    tabla = pd.DataFrame(
        {
            "f_i": conteo.astype(int),
            "h_i": conteo / n,
            "porcentaje_%": conteo / n * 100.0,
        }
    )
    tabla["F_i"] = tabla["f_i"].cumsum()
    tabla["H_i"] = tabla["h_i"].cumsum()
    tabla["porcentaje_acum_%"] = tabla["H_i"] * 100.0
    return tabla


def tabla_frecuencias_discreta(serie):
    """Tabla de frecuencias por valor para una variable discreta."""
    conteo = serie.value_counts().sort_index()
    n = int(conteo.sum())
    tabla = pd.DataFrame(
        {
            "x_i": conteo.index,
            "f_i": conteo.to_numpy(),
            "h_i": conteo.to_numpy() / n,
            "porcentaje_%": conteo.to_numpy() / n * 100.0,
        }
    )
    tabla["F_i"] = tabla["f_i"].cumsum()
    tabla["H_i"] = tabla["h_i"].cumsum()
    return tabla


def intervalos_sturges(x):
    """Regla de Sturges: k = 1 + 3,322 * log10(N); devuelve k, amplitud y limites."""
    datos = [float(v) for v in x]
    n = len(datos)
    if n < 2:
        raise ValueError("Se necesitan al menos dos observaciones.")
    k = math.ceil(1 + 3.322 * math.log10(n))
    minimo = min(datos)
    maximo = max(datos)
    amplitud = (maximo - minimo) / k
    limites = [minimo + i * amplitud for i in range(k + 1)]
    limites[-1] = maximo
    return k, amplitud, limites


def tabla_frecuencias_agrupada(x, k=None, limites=None):
    """Tabla de frecuencias agrupada en intervalos.

    Si no se pasan ``k`` ni ``limites`` se aplica la regla de Sturges.
    """
    serie = pd.Series(x).dropna()
    if limites is None:
        k_sturges, _, limites_sturges = intervalos_sturges(serie)
        limites = limites_sturges
        k = k_sturges if k is None else k
    else:
        k = len(limites) - 1
    limites = list(limites)
    etiquetas = [
        f"[{limites[i]:,.2f} - {limites[i + 1]:,.2f})" if i < k - 1 else f"[{limites[i]:,.2f} - {limites[i + 1]:,.2f}]"
        for i in range(k)
    ]
    cortes = pd.cut(serie, bins=limites, labels=etiquetas, include_lowest=True)
    conteo = cortes.value_counts(sort=False)
    n = int(conteo.sum())
    tabla = pd.DataFrame(
        {
            "Intervalo": conteo.index.astype(str),
            "Marca de clase": [(limites[i] + limites[i + 1]) / 2 for i in range(k)],
            "f_i": conteo.to_numpy(),
            "h_i": conteo.to_numpy() / n,
            "porcentaje_%": conteo.to_numpy() / n * 100.0,
        }
    )
    tabla["F_i"] = tabla["f_i"].cumsum()
    tabla["H_i"] = tabla["h_i"].cumsum()
    return tabla


def regla_tukey(x):
    """Regla de Tukey: limites Q1 - 1,5*RIC y Q3 + 1,5*RIC."""
    datos = pd.Series(x).dropna().astype(float)
    q1 = float(cuantil(datos, 0.25))
    q3 = float(cuantil(datos, 0.75))
    ric = q3 - q1
    return {
        "Q1": q1,
        "Q3": q3,
        "RIC": ric,
        "limite_inferior": q1 - 1.5 * ric,
        "limite_superior": q3 + 1.5 * ric,
    }


# =====================================================================
# PARTE 4 - PROBABILIDAD TOTAL Y TEOREMA DE BAYES
# =====================================================================

def probabilidad_total(priori, verosimilitud):
    """P(B) = suma de P(E_i) * P(B | E_i)."""
    priori = np.asarray(priori, dtype=float)
    verosimilitud = np.asarray(verosimilitud, dtype=float)
    if priori.shape != verosimilitud.shape:
        raise ValueError("Las dos listas deben tener la misma longitud.")
    if not np.isclose(priori.sum(), 1.0):
        raise ValueError("Las probabilidades a priori deben sumar 1.")
    return float((priori * verosimilitud).sum())


def bayes(priori, verosimilitud):
    """Probabilidades a posteriori P(E_i | B).

    Recibe dos listas o Series y devuelve un numpy.ndarray con la
    distribucion posterior, en el mismo orden que la entrada.
    """
    priori = np.asarray(priori, dtype=float)
    verosimilitud = np.asarray(verosimilitud, dtype=float)
    if priori.shape != verosimilitud.shape:
        raise ValueError("Las dos listas deben tener la misma longitud.")
    if not np.isclose(priori.sum(), 1.0):
        raise ValueError("Las probabilidades a priori deben sumar 1.")
    conjunta = priori * verosimilitud
    total = conjunta.sum()
    if total <= 0:
        raise ValueError("P(B) = 0: la evidencia observada es imposible.")
    return conjunta / total


# =====================================================================
# PARTE 5 - MODELOS DISCRETOS (implementacion propia)
# =====================================================================

def pmf_binomial(k, n, p):
    """P(X = k) para X ~ Binomial(n, p), calculada con math.comb."""
    if not 0 <= p <= 1:
        raise ValueError("p debe estar entre 0 y 1.")
    if not 0 <= k <= n:
        return 0.0
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def pmf_hipergeometrica(k, N, K, n):
    """P(X = k) para X ~ Hipergeometrica(N, K, n).

    N: tamano de la poblacion; K: casos con el atributo; n: tamano de la muestra.
    """
    minimo = max(0, n - (N - K))
    maximo = min(n, K)
    if not minimo <= k <= maximo:
        return 0.0
    return math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n)


def pmf_poisson(k, lam):
    """P(X = k) para X ~ Poisson(lambda), calculada con math.exp."""
    if lam < 0:
        raise ValueError("lambda no puede ser negativo.")
    if k < 0 or int(k) != k:
        return 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(int(k))


def pmf_empirica(serie):
    """Funcion de masa empirica p(y) = P(Y = y) de una serie discreta."""
    conteo = pd.Series(serie).dropna().value_counts().sort_index()
    total = int(conteo.sum())
    return pd.DataFrame(
        {"y": conteo.index.to_numpy(), "frecuencia": conteo.to_numpy(), "p(y)": conteo.to_numpy() / total}
    )


def fda_empirica(serie):
    """Funcion de distribucion acumulada empirica F(y) = P(Y <= y)."""
    tabla = pmf_empirica(serie)
    tabla["F(y)"] = tabla["p(y)"].cumsum()
    return tabla


def esperanza_pmf(valores, probabilidades):
    """E(Y) = suma de y * p(y)."""
    y = np.asarray(valores, dtype=float)
    p = np.asarray(probabilidades, dtype=float)
    if y.shape != p.shape:
        raise ValueError("Los valores y las probabilidades deben tener igual longitud.")
    return float((y * p).sum())


def varianza_pmf(valores, probabilidades):
    """Var(Y) = E(Y^2) - [E(Y)]^2."""
    y = np.asarray(valores, dtype=float)
    p = np.asarray(probabilidades, dtype=float)
    if y.shape != p.shape:
        raise ValueError("Los valores y las probabilidades deben tener igual longitud.")
    esperanza = (y * p).sum()
    esperanza_cuadrado = ((y ** 2) * p).sum()
    return float(esperanza_cuadrado - esperanza ** 2)
