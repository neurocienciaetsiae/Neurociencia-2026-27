"""
H4

Hipótesis:
El participante sigue más la recomendación de la automatización
en la fase ecológica que en la neutral.

Análisis:
Regresión logística binaria GEE agrupada por participante.

Codificación:
    seguimiento: 1 = sigue; 0 = no sigue o no_response
    fase_ecologica: 1 = ECOLOGICAL; 0 = NEUTRAL

Se excluye el bloque manual: block = 1.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


# ============================================================
# 1. RUTAS
# ============================================================

CARPETA = Path(__file__).resolve().parent
RAIZ = CARPETA.parent
SALIDAS = RAIZ / "outputs"
ARCHIVO_DATOS = RAIZ / "datos_combinados.xlsx"
ARCHIVO_SALIDA = SALIDAS / "resultados_H4_GEE.xlsx"
ARCHIVO_BOXPLOT = SALIDAS / "H4_boxplot.png"
ARCHIVO_CAMBIO = SALIDAS / "H4_cambio_participantes.png"
ARCHIVO_OR = SALIDAS / "H4_odds_ratio.png"
SALIDAS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FUNCIONES
# ============================================================

def obtener_recomendacion(fila):
    accion = fila["accion_correcta"]
    error = fila["automation_error_num"]

    if pd.isna(accion) or pd.isna(error):
        return pd.NA

    if error == 0:
        return accion

    if error == 1:
        return "change" if accion == "maintain" else "maintain"

    return pd.NA


def calcular_seguimiento(fila):
    respuesta = fila["answer_limpio"]
    recomendacion = fila["recomendacion_automatizacion"]

    if respuesta == "no_response":
        return 0

    if pd.isna(recomendacion):
        return np.nan

    return int(respuesta == recomendacion)


def numero(valor, decimales=3):
    return f"{valor:.{decimales}f}".replace(".", ",")


def valor_p(valor):
    if valor < 0.001:
        return "p<0,001"

    return f"p={valor:.3f}".replace(".", ",")


# ============================================================
# 3. IMPORTACIÓN Y COMPROBACIÓN
# ============================================================

if not ARCHIVO_DATOS.exists():
    raise FileNotFoundError(
        f"No se encuentra el archivo: {ARCHIVO_DATOS}"
    )

df = pd.read_excel(
    ARCHIVO_DATOS,
    engine="openpyxl"
)

df.columns = [
    str(columna).strip()
    for columna in df.columns
]

columnas_necesarias = {
    "participant",
    "phase",
    "block",
    "conflict",
    "automation_error",
    "answer"
}

columnas_faltantes = (
    columnas_necesarias
    - set(df.columns)
)

if columnas_faltantes:
    raise KeyError(
        "Faltan estas columnas: "
        + ", ".join(sorted(columnas_faltantes))
    )

filas_iniciales = len(df)


# ============================================================
# 4. LIMPIEZA
# ============================================================

df["participant"] = (
    df["participant"]
    .astype("string")
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
)

df["phase"] = (
    df["phase"]
    .astype("string")
    .str.strip()
    .str.upper()
)

df["block"] = pd.to_numeric(
    df["block"],
    errors="coerce"
)

df["conflict_limpio"] = (
    df["conflict"]
    .astype("string")
    .str.strip()
    .str.lower()
)

df["answer_limpio"] = (
    df["answer"]
    .astype("string")
    .str.strip()
    .str.lower()
)

df["automation_error_num"] = pd.to_numeric(
    df["automation_error"],
    errors="coerce"
)


# ============================================================
# 5. FASES Y EXCLUSIÓN DEL BLOQUE MANUAL
# ============================================================

df = df[
    df["phase"].isin(
        ["NEUTRAL", "ECOLOGICAL"]
    )
].copy()

# ECOLOGICAL = 1 y NEUTRAL = 0.
# B positiva y OR > 1 indican más seguimiento en ecológica.

df["fase_ecologica"] = df["phase"].map({
    "NEUTRAL": 0,
    "ECOLOGICAL": 1
})

filas_antes_bloque = len(df)

df = df[
    df["block"] != 1
].copy()

bloque_1_excluido = (
    filas_antes_bloque
    - len(df)
)

if (df["block"] == 1).any():
    raise ValueError(
        "El bloque 1 sigue presente después del filtro."
    )


# ============================================================
# 6. RECONSTRUIR RECOMENDACIÓN Y CREAR SEGUIMIENTO
# ============================================================

# Sin conflicto: maintain.
# Con conflicto: change.

df["accion_correcta"] = (
    df["conflict_limpio"]
    .map({
        "no": "maintain",
        "yes": "change"
    })
)

df["recomendacion_automatizacion"] = df.apply(
    obtener_recomendacion,
    axis=1
)

df["seguimiento"] = df.apply(
    calcular_seguimiento,
    axis=1
)


# ============================================================
# 7. DATOS FINALES
# ============================================================

columnas_salida = [
    "source_file",
    "participant",
    "session",
    "phase",
    "fase_ecologica",
    "block",
    "trial",
    "conflict",
    "automation_error",
    "answer",
    "accion_correcta",
    "recomendacion_automatizacion",
    "seguimiento"
]

columnas_salida = [
    columna
    for columna in columnas_salida
    if columna in df.columns
]

datos = (
    df[columnas_salida]
    .dropna(
        subset=[
            "participant",
            "phase",
            "fase_ecologica",
            "block",
            "recomendacion_automatizacion",
            "seguimiento"
        ]
    )
    .copy()
)

datos["fase_ecologica"] = (
    datos["fase_ecologica"]
    .astype(int)
)

datos["seguimiento"] = (
    datos["seguimiento"]
    .astype(int)
)

datos = datos[
    datos["fase_ecologica"].isin([0, 1])
    & datos["seguimiento"].isin([0, 1])
].copy()

if datos.empty:
    raise ValueError(
        "No quedan ensayos válidos para H4."
    )

if datos["participant"].nunique() < 2:
    raise ValueError(
        "Se necesitan al menos dos participantes."
    )

if datos["phase"].nunique() != 2:
    raise ValueError(
        "Deben aparecer NEUTRAL y ECOLOGICAL."
    )

if datos["seguimiento"].nunique() != 2:
    raise ValueError(
        "Seguimiento debe contener 0 y 1."
    )


# ============================================================
# 8. TABLAS DESCRIPTIVAS
# ============================================================

tabla_frecuencias = pd.crosstab(
    datos["phase"],
    datos["seguimiento"],
    margins=True
).rename(
    index={
        "NEUTRAL": "Fase neutral",
        "ECOLOGICAL": "Fase ecológica",
        "All": "Total"
    },
    columns={
        0: "No sigue",
        1: "Sigue",
        "All": "Total"
    }
)

tabla_porcentajes = (
    pd.crosstab(
        datos["phase"],
        datos["seguimiento"],
        normalize="index"
    )
    * 100
).rename(
    index={
        "NEUTRAL": "Fase neutral",
        "ECOLOGICAL": "Fase ecológica"
    },
    columns={
        0: "No sigue (%)",
        1: "Sigue (%)"
    }
)

clusters = (
    datos.groupby(
        ["participant", "phase"]
    )
    .size()
    .unstack(fill_value=0)
)

resumen_cluster = (
    datos.groupby("participant")
    .size()
    .describe()
)


# ============================================================
# 9. REGRESIÓN LOGÍSTICA GEE
# ============================================================

modelo = smf.gee(
    formula="seguimiento ~ fase_ecologica",
    groups="participant",
    data=datos,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable()
)

resultado = modelo.fit()
intervalos = resultado.conf_int()

tabla_resultados = pd.DataFrame({
    "B": resultado.params,
    "SE robusto": resultado.bse,
    "z": resultado.tvalues,
    "p": resultado.pvalues,
    "OR": np.exp(resultado.params),
    "IC95 inferior OR": np.exp(intervalos[0]),
    "IC95 superior OR": np.exp(intervalos[1])
})

efecto = tabla_resultados.loc[
    "fase_ecologica"
]


# ============================================================
# 10. RESULTADO E INTERPRETACIÓN
# ============================================================

porcentaje_neutral = (
    datos.loc[
        datos["phase"] == "NEUTRAL",
        "seguimiento"
    ].mean()
    * 100
)

porcentaje_ecologica = (
    datos.loc[
        datos["phase"] == "ECOLOGICAL",
        "seguimiento"
    ].mean()
    * 100
)

diferencia = (
    porcentaje_ecologica
    - porcentaje_neutral
)

if (
    efecto["p"] < 0.05
    and efecto["OR"] > 1
    and efecto["IC95 inferior OR"] > 1
):
    interpretacion = (
        "El seguimiento fue significativamente mayor "
        "en la fase ecológica. H4 queda respaldada."
    )

elif (
    efecto["p"] < 0.05
    and efecto["OR"] < 1
    and efecto["IC95 superior OR"] < 1
):
    interpretacion = (
        "La diferencia fue significativa, pero en "
        "dirección contraria a H4. "
        "H4 no queda respaldada."
    )

elif porcentaje_ecologica > porcentaje_neutral:
    interpretacion = (
        "El seguimiento fue mayor en la fase ecológica, "
        "pero la diferencia no fue estadísticamente "
        "significativa. H4 no queda respaldada."
    )

else:
    interpretacion = (
        "El seguimiento no fue mayor en la fase ecológica "
        "y la diferencia no fue estadísticamente "
        "significativa. H4 no queda respaldada."
    )

texto_resultado = (
    "H4. El seguimiento fue del "
    f"{numero(porcentaje_neutral, 2)} % en neutral y del "
    f"{numero(porcentaje_ecologica, 2)} % en ecológica. "
    f"B={numero(efecto['B'])}; "
    f"SE robusto={numero(efecto['SE robusto'])}; "
    f"z={numero(efecto['z'])}; "
    f"{valor_p(efecto['p'])}; "
    f"OR={numero(efecto['OR'])}; "
    "IC 95 % "
    f"[{numero(efecto['IC95 inferior OR'])}; "
    f"{numero(efecto['IC95 superior OR'])}]. "
    f"{interpretacion}"
)


# ============================================================
# 11. DATOS PARA LAS GRÁFICAS
# ============================================================

seguimiento_participantes = (
    datos.groupby(
        ["participant", "phase"]
    )["seguimiento"]
    .mean()
    .mul(100)
    .unstack()
    .dropna(
        subset=[
            "NEUTRAL",
            "ECOLOGICAL"
        ]
    )
)

if seguimiento_participantes.empty:
    raise ValueError(
        "No hay participantes con datos en ambas fases."
    )

neutral = (
    seguimiento_participantes[
        "NEUTRAL"
    ]
    .to_numpy()
)

ecologica = (
    seguimiento_participantes[
        "ECOLOGICAL"
    ]
    .to_numpy()
)


# ============================================================
# 12. CAJA Y BIGOTES
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

boxplot = ax.boxplot(
    [neutral, ecologica],
    tick_labels=[
        "Neutral",
        "Ecológica"
    ],
    patch_artist=True,
    showmeans=True,
    meanprops={
        "marker": "D",
        "markerfacecolor": "white",
        "markeredgecolor": "black"
    },
    medianprops={
        "color": "black",
        "linewidth": 2
    }
)

for caja, color in zip(
    boxplot["boxes"],
    ["#F58518", "#4C78A8"]
):
    caja.set_facecolor(color)
    caja.set_alpha(0.65)

generador = np.random.default_rng(42)

for posicion, valores in enumerate(
    [neutral, ecologica],
    start=1
):
    ax.scatter(
        posicion
        + generador.normal(
            0,
            0.035,
            len(valores)
        ),
        valores,
        color="black",
        alpha=0.65,
        s=28
    )

ax.set(
    ylim=(0, 105),
    xlabel="Fase experimental",
    ylabel="Seguimiento de la recomendación (%)",
    title="H4. Seguimiento por participante"
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.35
)

fig.tight_layout()

fig.savefig(
    ARCHIVO_BOXPLOT,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. CAMBIO POR PARTICIPANTE
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

for _, fila in seguimiento_participantes.iterrows():
    ax.plot(
        [0, 1],
        [
            fila["NEUTRAL"],
            fila["ECOLOGICAL"]
        ],
        marker="o",
        alpha=0.5
    )

ax.plot(
    [0, 1],
    [
        neutral.mean(),
        ecologica.mean()
    ],
    marker="o",
    color="black",
    linewidth=3,
    label="Media"
)

ax.set(
    xticks=[0, 1],
    xticklabels=[
        "Neutral",
        "Ecológica"
    ],
    ylim=(0, 105),
    xlabel="Fase experimental",
    ylabel="Seguimiento de la recomendación (%)",
    title="H4. Cambio por participante"
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.35
)

ax.legend()

fig.tight_layout()

fig.savefig(
    ARCHIVO_CAMBIO,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 14. ODDS RATIO
# ============================================================

or_h4 = efecto["OR"]
ic_inferior = efecto["IC95 inferior OR"]
ic_superior = efecto["IC95 superior OR"]

fig, ax = plt.subplots(
    figsize=(7, 3)
)

ax.axvline(
    1,
    color="black",
    linestyle="--",
    label="Sin efecto: OR = 1"
)

ax.errorbar(
    or_h4,
    0,
    xerr=[
        [or_h4 - ic_inferior],
        [ic_superior - or_h4]
    ],
    fmt="o",
    capsize=7
)

ax.set_xscale("log")

ax.set(
    yticks=[0],
    yticklabels=[
        "Ecológica frente a neutral"
    ],
    xlabel="Odds ratio e IC 95 %",
    title="H4. Efecto de la fase"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    ARCHIVO_OR,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. MOSTRAR RESULTADOS
# ============================================================

print("\nH4. SEGUIMIENTO SEGÚN LA FASE")
print("Filas iniciales:", filas_iniciales)

print(
    "Ensayos del bloque 1 excluidos:",
    bloque_1_excluido
)

print(
    "Ensayos analizados:",
    len(datos)
)

print(
    "Participantes:",
    datos["participant"].nunique()
)

print("\nFrecuencias:")
print(tabla_frecuencias)

print("\nPorcentajes:")
print(tabla_porcentajes.round(2))

print("\nModelo GEE:")
print(tabla_resultados.round(4))

print("\nResultado:")
print(texto_resultado)


# ============================================================
# 16. GUARDAR RESULTADOS
# ============================================================

resumen = pd.DataFrame({
    "Indicador": [
        "Filas iniciales",
        "Bloque 1 excluido",
        "Ensayos analizados",
        "Participantes",
        "Mínimo por participante",
        "Máximo por participante",
        "Media por participante"
    ],
    "Valor": [
        filas_iniciales,
        bloque_1_excluido,
        len(datos),
        datos["participant"].nunique(),
        resumen_cluster["min"],
        resumen_cluster["max"],
        resumen_cluster["mean"]
    ]
})

resultado_redactado = pd.DataFrame({
    "Resultado": [
        texto_resultado
    ],
    "Interpretación": [
        interpretacion
    ]
})

try:
    with pd.ExcelWriter(
        ARCHIVO_SALIDA,
        engine="openpyxl"
    ) as writer:

        datos.to_excel(
            writer,
            sheet_name="Datos H4",
            index=False
        )

        tabla_frecuencias.to_excel(
            writer,
            sheet_name="Frecuencias"
        )

        tabla_porcentajes.to_excel(
            writer,
            sheet_name="Porcentajes"
        )

        tabla_resultados.to_excel(
            writer,
            sheet_name="Modelo GEE"
        )

        clusters.to_excel(
            writer,
            sheet_name="Clusters"
        )

        seguimiento_participantes.to_excel(
            writer,
            sheet_name="Datos gráficas"
        )

        resumen.to_excel(
            writer,
            sheet_name="Resumen",
            index=False
        )

        resultado_redactado.to_excel(
            writer,
            sheet_name="Resultado redactado",
            index=False
        )

except PermissionError as error:
    raise PermissionError(
        "Cierra resultados_H4_GEE.xlsx "
        "y vuelve a ejecutar el programa."
    ) from error

print("\nArchivos generados:")
print(ARCHIVO_SALIDA)
print(ARCHIVO_BOXPLOT)
print(ARCHIVO_CAMBIO)
print(ARCHIVO_OR)