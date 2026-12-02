# Trabajo Final Integrador — Probabilidad y Estadística

**Cátedra:** Probabilidad y Estadística — UTN Facultad Regional Resistencia
**Unidades cubiertas:** 1 a 5 (estadística descriptiva, probabilidad, probabilidad condicional y total, teorema de Bayes, variables aleatorias y modelos discretos)
**Variable eje (X):** `Fare` (tarifa pagada por el pasaje)

## Estructura del proyecto

```
TFI-Probabilidad-Estadistica/
├── datos/
│   ├── titanic.csv            # base original (891 filas, 12 columnas)
│   ├── titanic_limpio.csv     # población limpia derivada por el notebook
│   └── parametros.json        # parámetros clave exportados al cierre
├── notebooks/
│   └── tfi_analisis.ipynb     # entrega principal, ejecutable de punta a punta
├── figuras/                   # gráficos exportados (PNG, dpi=150)
├── informe/                   # informe escrito en LaTeX + PDF
├── funciones.py               # implementaciones propias (sin pandas/numpy donde se exige)
├── requirements.txt
└── README.md
```

## Ficha de la base

- **Fuente:** dataset público del RMS Titanic (el clásico `titanic.csv` de 891 pasajeros con etiqueta real de supervivencia).
- **Tamaño:** 891 filas × 12 columnas. Una fila = un pasajero.
- **Columnas:** `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`.
- **Valores faltantes relevantes:** `Age` 177 (19.9 %, imputados por mediana en la limpieza), `Cabin` 687, `Embarked` 2.
- **Variable de estudio:** `Fare` (contínua, £, mín. 0,00 – máx. 512,33).

### Nota sobre el uso del dataset

La consigna desaconseja usar bases "juguete" muy difundidas. **El docente autorizó expresamente trabajar con el dataset del Titanic** para este grupo, de modo que su uso aquí es legítimo y está respaldado por esa autorización.

## Roles de las variables (esquema X, W, G, O, B, U)

| Rol | Variable | Tipo | Descripción |
|---|---|---|---|
| **X** | `Fare` | cuantitativa continua | Tarifa del pasaje; variable eje del análisis descriptivo. |
| **W** | `familiares_a_bordo` | cuantitativa discreta | Derivada como `SibSp + Parch` (familiares directos a bordo). |
| **G** | `Sex` | cualitativa nominal | Sexo del pasajero (`female` / `male`). |
| **O** | `Pclass` | cualitativa ordinal | Clase del pasaje, ordenada 1.ª < 2.ª < 3.ª. |
| **B** | `Survived` | cualitativa nominal (dicotómica) | Evento de interés: sobrevivió (1) / no sobrevivió (0). |
| **U** | `Ticket` | identificador de unidad | Grupo de reserva; define las unidades de la variable aleatoria de la Parte 5. |

- `o_3` es la propia `Pclass` (ya tiene 3 categorías ordenadas); se documenta así en el notebook.
- **Población chica** para comparar hipergeométrica vs. binomial: 1.ª clase (N = 216, K = 136).

## Contenido de las partes

1. **Parte 1 — Base y roles.** Carga, calidad de datos, limpieza, construcción de roles y población `df_pob`.
2. **Parte 2 — Descriptiva.** Tablas de frecuencia (Sturges para X), medidas de posición/dispersión/forma, regla de Tukey para atípicos, cruces X × G y O × G.
3. **Parte 3 — Probabilidad.** Conjuntos, probabilidad clásica, regla de la suma, De Morgan, independencia, exclusión mutua, combinatoria sin reposición y verificación por simulación.
4. **Parte 4 — Probabilidad condicional y Bayes.** Partición por clase, probabilidad total, teorema de Bayes y lectura tasa vs. volumen.
5. **Parte 5 — Variables aleatorias.** Variable empírica Y (sobrevivientes por `Ticket`) con su PMF/FDA, distribución binomial, hipergeométrica, Poisson y simulación Monte Carlo.

## Cómo ejecutar

1. Instalar dependencias:

   ```
   pip install -r requirements.txt
   ```

2. Abrir `notebooks/tfi_analisis.ipynb` y correr **Restart & Run All**. El notebook resuelve rutas de forma relativa a la raíz del proyecto: crea/actualiza `datos/` y `figuras/` al ejecutarse.
3. Todos los resultados son reproducibles: la semilla está fijada en 2026.

## Criterios metodológicos

- Todas las medidas de dispersión usan **`ddof=0`** (varianza poblacional), coherente con que se trabaja con la población completa de 891 pasajeros.
- Las implementaciones propias (`media`, `varianza_pob`, `mediana`, `moda`, `cuantil`, `coef_variacion`, tablas de frecuencia, Sturges, Tukey, Bayes, PMF binomial/hipergeométrica/Poisson) están en `funciones.py` y se contrastan contra `pandas`/`scipy` dentro del notebook.

## Corrección importante sobre la base

El material previo del grupo usaba `tested.csv` (418 filas, split de test de Kaggle). **Se reemplazó por `titanic.csv` (891 filas, etiquetas reales)** por un defecto verificado en `tested.csv`: su columna `Survived` coincide exactamente con `Sex == "female"` en las 418 filas (0 discrepancias). Es decir, `tested.csv` no trae la supervivencia real, sino la predicción ingenua del archivo `gender_submission.csv`. Cualquier análisis descriptivo o probabilístico sobre esa columna habría sido inválido. Se recomienda confirmar con el docente que se trabaja con el conjunto de 891 filas con etiqueta real.
