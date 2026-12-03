"""
H3

Hipótesis:
Una recomendación correcta aumenta la probabilidad de acertar.

Análisis:
Regresión logística binaria GEE agrupada por participante,
controlando la fase experimental.

Codificación:
    acierto: 1 = acierto; 0 = fallo o no_response
    recomendacion_correcta: 1 = correcta; 0 = incorrecta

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
ARCHIVO_SALIDA = SALIDAS / "resultados_H3_GEE.xlsx"
ARCHIVO_BOXPLOT = SALIDAS / "H3_boxplot.png"
ARCHIVO_CAMBIO = SALIDAS / "H3_cambio_participantes.png"
ARCHIVO_OR = SALIDAS / "H3_odds_ratio.png"
SALIDAS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FUNCIONES
# ============================================================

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
    "automation_error",
    "answer",
    "correct"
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

df["acierto"] = pd.to_numeric(
    df["correct"],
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
# 6. CREAR VARIABLES DE H3
# ============================================================

# Los ensayos no_response se consideran no aciertos.

df.loc[
    df["answer_limpio"] == "no_response",
    "acierto"
] = 0


# automation_error = 0:
# recomendación correcta.
#
# automation_error = 1:
# recomendación incorrecta.

df["recomendacion_correcta"] = (
    df["automation_error_num"]
    .map({
        0: 1,
        1: 0
    })
)


# ============================================================
# 7. DATOS FINALES
# ============================================================

columnas_salida = [
    "source_file",
    "participant",
    "session",
    "phase",
    "block",
    "trial",
    "answer",
    "correct",
    "automation_error",
    "acierto",
    "recomendacion_correcta"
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
            "block",
            "acierto",
            "recomendacion_correcta"
        ]
    )
    .copy()
)

datos["acierto"] = (
    datos["acierto"]
    .astype(int)
)

datos["recomendacion_correcta"] = (
    datos["recomendacion_correcta"]
    .astype(int)
)

datos = datos[
    datos["acierto"].isin([0, 1])
    & datos["recomendacion_correcta"].isin([0, 1])
].copy()

if datos.empty:
    raise ValueError(
        "No quedan ensayos válidos para H3."
    )

if datos["participant"].nunique() < 2:
    raise ValueError(
        "Se necesitan al menos dos participantes."
    )

if datos["phase"].nunique() != 2:
    raise ValueError(
        "Deben aparecer NEUTRAL y ECOLOGICAL."
    )

if datos["acierto"].nunique() != 2:
    raise ValueError(
        "Acierto debe contener 0 y 1."
    )

if datos["recomendacion_correcta"].nunique() != 2:
    raise ValueError(
        "Recomendacion_correcta debe contener 0 y 1."
    )


# ============================================================
# 8. TABLAS DESCRIPTIVAS
# ============================================================

tabla_frecuencias = pd.crosstab(
    datos["recomendacion_correcta"],
    datos["acierto"],
    margins=True
).rename(
    index={
        0: "Recomendación incorrecta",
        1: "Recomendación correcta",
        "All": "Total"
    },
    columns={
        0: "No acierto",
        1: "Acierto",
        "All": "Total"
    }
)

tabla_porcentajes = (
    pd.crosstab(
        datos["recomendacion_correcta"],
        datos["acierto"],
        normalize="index"
    )
    * 100
).rename(
    index={
        0: "Recomendación incorrecta",
        1: "Recomendación correcta"
    },
    columns={
        0: "No acierto (%)",
        1: "Acierto (%)"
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

# El modelo comprueba el efecto de la recomendación correcta
# y controla las posibles diferencias entre las dos fases.

modelo = smf.gee(
    formula=(
        "acierto ~ recomendacion_correcta "
        "+ C(phase, Treatment(reference='NEUTRAL'))"
    ),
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
    "recomendacion_correcta"
]


# ============================================================
# 10. RESULTADO E INTERPRETACIÓN
# ============================================================

porcentaje_incorrecta = (
    datos.loc[
        datos["recomendacion_correcta"] == 0,
        "acierto"
    ].mean()
    * 100
)

porcentaje_correcta = (
    datos.loc[
        datos["recomendacion_correcta"] == 1,
        "acierto"
    ].mean()
    * 100
)

diferencia = (
    porcentaje_correcta
    - porcentaje_incorrecta
)

if (
    efecto["p"] < 0.05
    and efecto["OR"] > 1
    and efecto["IC95 inferior OR"] > 1
):
    interpretacion = (
        "Una recomendación correcta aumentó "
        "significativamente la probabilidad de acierto. "
        "H3 queda respaldada."
    )

elif (
    efecto["p"] < 0.05
    and efecto["OR"] < 1
    and efecto["IC95 superior OR"] < 1
):
    interpretacion = (
        "El efecto fue significativo, pero en dirección "
        "contraria a H3. H3 no queda respaldada."
    )

else:
    interpretacion = (
        "No se observó un efecto estadísticamente "
        "significativo. H3 no queda respaldada."
    )

texto_resultado = (
    "H3. El acierto fue del "
    f"{numero(porcentaje_incorrecta, 2)} % con recomendación "
    "incorrecta y del "
    f"{numero(porcentaje_correcta, 2)} % con recomendación "
    "correcta. "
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

# Cada punto representa el porcentaje de acierto
# de un participante para cada tipo de recomendación.

acierto_participantes = (
    datos.groupby(
        [
            "participant",
            "recomendacion_correcta"
        ]
    )["acierto"]
    .mean()
    .mul(100)
    .unstack()
    .dropna(
        subset=[
            0,
            1
        ]
    )
)

if acierto_participantes.empty:
    raise ValueError(
        "No hay participantes con ambos tipos "
        "de recomendación."
    )

incorrecta = (
    acierto_participantes[0]
    .to_numpy()
)

correcta = (
    acierto_participantes[1]
    .to_numpy()
)


# ============================================================
# 12. CAJA Y BIGOTES
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

boxplot = ax.boxplot(
    [
        incorrecta,
        correcta
    ],
    tick_labels=[
        "Incorrecta",
        "Correcta"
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
    [
        "#E45756",
        "#54A24B"
    ]
):
    caja.set_facecolor(color)
    caja.set_alpha(0.65)

generador = np.random.default_rng(42)

for posicion, valores in enumerate(
    [
        incorrecta,
        correcta
    ],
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
    xlabel="Tipo de recomendación",
    ylabel="Acierto (%)",
    title="H3. Acierto por participante"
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

for _, fila in acierto_participantes.iterrows():
    ax.plot(
        [0, 1],
        [
            fila[0],
            fila[1]
        ],
        marker="o",
        alpha=0.5
    )

ax.plot(
    [0, 1],
    [
        incorrecta.mean(),
        correcta.mean()
    ],
    marker="o",
    color="black",
    linewidth=3,
    label="Media"
)

ax.set(
    xticks=[
        0,
        1
    ],
    xticklabels=[
        "Incorrecta",
        "Correcta"
    ],
    ylim=(0, 105),
    xlabel="Tipo de recomendación",
    ylabel="Acierto (%)",
    title="H3. Cambio del acierto por participante"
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

or_h3 = efecto[
    "OR"
]

ic_inferior = efecto[
    "IC95 inferior OR"
]

ic_superior = efecto[
    "IC95 superior OR"
]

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
    or_h3,
    0,
    xerr=[
        [or_h3 - ic_inferior],
        [ic_superior - or_h3]
    ],
    fmt="o",
    capsize=7
)

ax.set_xscale("log")

ax.set(
    yticks=[0],
    yticklabels=[
        "Correcta frente a incorrecta"
    ],
    xlabel="Odds ratio e IC 95 %",
    title="H3. Efecto de la recomendación"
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

print("\nH3. RENDIMIENTO")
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
        "Media por participante",
        "Diferencia de acierto en puntos porcentuales"
    ],
    "Valor": [
        filas_iniciales,
        bloque_1_excluido,
        len(datos),
        datos["participant"].nunique(),
        resumen_cluster["min"],
        resumen_cluster["max"],
        resumen_cluster["mean"],
        diferencia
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
            sheet_name="Datos H3",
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

        acierto_participantes.to_excel(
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
        "Cierra resultados_H3_GEE.xlsx "
        "y vuelve a ejecutar el programa."
    ) from error

print("\nArchivos generados:")
print(ARCHIVO_SALIDA)
print(ARCHIVO_BOXPLOT)
print(ARCHIVO_CAMBIO)
print(ARCHIVO_OR)