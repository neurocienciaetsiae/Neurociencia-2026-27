import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

# ==============================================================================
# 1. CARGAR DATOS DESDE 'datos_combinados.xlsx'
# ==============================================================================
archivo = "datos_combinados.xlsx"
df_trials = pd.read_excel(archivo, sheet_name="TRIALS")
df_quest = pd.read_excel(archivo, sheet_name="QUESTIONNAIRES")

df_trials.columns = df_trials.columns.str.strip().str.lower()
df_quest.columns = df_quest.columns.str.strip().str.lower()

# Confianza media por participante, fase y bloque (bloques automatizados 2, 3, 4 y 5)
df_auto = df_trials[df_trials["block"].isin([2, 3, 4, 5])].copy()
df_auto["trust"] = pd.to_numeric(df_auto["trust"], errors="coerce")

conf_por_bloque = (
    df_auto.groupby(["participant", "phase", "block"], as_index=False)["trust"]
    .mean()
    .rename(columns={"trust": "Confianza_Bloque"})
)

# Predisposición previa (Cuestionario Rice / willingness)
col_cuest = [
    c for c in df_quest.columns
    if df_quest[c].astype(str).str.contains("willingness", case=False, na=False).any()
][0]

col_resp = [
    c for c in df_quest.columns
    if any(k in c for k in ["ans", "resp", "val", "score", "rating"])
][0]

df_will = df_quest[
    df_quest[col_cuest].astype(str).str.contains("willingness", case=False, na=False)
].copy()
df_will[col_resp] = pd.to_numeric(df_will[col_resp], errors="coerce")

predisposicion = (
    df_will.groupby(["participant", "phase"], as_index=False)[col_resp]
    .mean()
    .rename(columns={col_resp: "Predisposicion"})
)

# Tabla maestra con predisposición y confianza por bloque (32 filas por bloque)
df_h5a = conf_por_bloque.merge(predisposicion, on=["participant", "phase"], how="inner")

# Tabla en formato ancho (32 filas: 1 columna por bloque) para la pestaña 1 del Excel
df_wide = (
    df_h5a.pivot(index=["participant", "phase", "Predisposicion"], columns="block", values="Confianza_Bloque")
    .reset_index()
    .rename(columns={2: "Trust_B2", 3: "Trust_B3", 4: "Trust_B4", 5: "Trust_B5"})
)

# ==============================================================================
# 2. AJUSTAR REGRESIÓN LINEAL SIMPLE PARA CADA UNO DE LOS 4 BLOQUES (N = 32)
# ==============================================================================
modelos_bloques = {}
filas_resumen = []

nombres_bloques = {
    2: "Bloque II (100% Fiabilidad - Inicio)",
    3: "Bloque III (100% Fiabilidad - Pre-fallo)",
    4: "Bloque IV (50% Fiabilidad - Fallos)",
    5: "Bloque V (100% Fiabilidad - Recuperación)",
}

for b in [2, 3, 4, 5]:
    sub = df_h5a[df_h5a["block"] == b]
    mod = smf.ols("Confianza_Bloque ~ Predisposicion", data=sub).fit()
    modelos_bloques[b] = mod

    filas_resumen.append({
        "Bloque": nombres_bloques[b],
        "N": int(mod.nobs),
        "Intercepto_b0": round(mod.params["Intercept"], 4),
        "Pendiente_b1_Predisposicion": round(mod.params["Predisposicion"], 4),
        "Error_Estandar": round(mod.bse["Predisposicion"], 4),
        "t": round(mod.tvalues["Predisposicion"], 4),
        "p_valor": round(mod.pvalues["Predisposicion"], 4),
        "IC_95_Inf": round(mod.conf_int().loc["Predisposicion", 0], 4),
        "IC_95_Sup": round(mod.conf_int().loc["Predisposicion", 1], 4),
        "R2": round(mod.rsquared, 4),
        "R2_Ajustada": round(mod.rsquared_adj, 4),
        "F": round(mod.fvalue, 4),
        "Prob_F": round(mod.f_pvalue, 4),
        "Significativo_005": "SÍ" if mod.pvalues["Predisposicion"] < 0.05 else "NO",
    })

df_resumen = pd.DataFrame(filas_resumen)
print("=== RESUMEN H5.A POR BLOQUES (REGRESIÓN SIMPLE, N = 32) ===")
print(df_resumen.to_string(index=False))


def extraer_tablas_ols(modelo):
    resumen = modelo.summary()
    t_ajuste = pd.DataFrame(resumen.tables[0].data)
    t_coef = pd.DataFrame(resumen.tables[1].data[1:], columns=resumen.tables[1].data[0])
    t_supuestos = pd.DataFrame(resumen.tables[2].data)
    return t_ajuste, t_coef, t_supuestos


# ==============================================================================
# 3. EXPORTAR EXCEL DE RESULTADOS ('resultados_H5A_por_bloques.xlsx')
# ==============================================================================
archivo_salida = "resultados_H5A_por_bloques.xlsx"

with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
    df_wide.to_excel(writer, sheet_name="Datos_32_filas", index=False)
    df_resumen.to_excel(writer, sheet_name="Resumen_4_Bloques", index=False)

    for b in [2, 3, 4, 5]:
        nombre_hoja = f"H5A_Bloque_{b}"
        t1, t2, t3 = extraer_tablas_ols(modelos_bloques[b])
        t1.to_excel(writer, sheet_name=nombre_hoja, startrow=0, index=False, header=False)
        t2.to_excel(writer, sheet_name=nombre_hoja, startrow=11, index=False)
        t3.to_excel(writer, sheet_name=nombre_hoja, startrow=16, index=False, header=False)

print(f"\n✅ Excel generado: '{archivo_salida}'")

# ==============================================================================
# 4. GENERAR LAS 4 GRÁFICAS INDIVIDUALES SIN SOMBREADO (300 DPI)
# ==============================================================================
sns.set_style("whitegrid")
x_vals = np.linspace(df_h5a["Predisposicion"].min(), df_h5a["Predisposicion"].max(), 100)

estilos = [
    ("NEUTRAL", "Datos Neutral", "#0088CC"),
    ("ECOLOGICAL", "Datos Ecológica", "#E05A47"),
]

for b in [2, 3, 4, 5]:
    sub_b = df_h5a[df_h5a["block"] == b]
    mod = modelos_bloques[b]

    fig, ax = plt.subplots(figsize=(6.8, 5.2))

    for fase_cod, etiqueta, color in estilos:
        sub = sub_b[sub_b["phase"].str.upper() == fase_cod]
        ax.scatter(
            sub["Predisposicion"],
            sub["Confianza_Bloque"],
            color=color,
            s=65,
            alpha=0.88,
            label=etiqueta,
        )

    y_pred = mod.predict(pd.DataFrame({"Predisposicion": x_vals}))
    ax.plot(
        x_vals,
        y_pred,
        color="#1F2937",
        linewidth=2.5,
        label="Recta OLS Simple (N = 32)",
    )

    b0 = mod.params["Intercept"]
    b1 = mod.params["Predisposicion"]
    pval = mod.pvalues["Predisposicion"]
    r2 = mod.rsquared
    signo = "+" if b1 >= 0 else "-"

    ax.text(
        0.04,
        0.95,
        f"Regresión Simple (N = 32):\n"
        f"y = {b0:.3f} {signo} {abs(b1):.3f}x\n"
        f"R² = {r2:.3f} | β = {b1:.3f} (p = {pval:.3f})",
        transform=ax.transAxes,
        fontsize=9.8,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.92),
    )

    ax.set_ylim(0.8, 5.5)
    ax.set_title(f"H5.A — {nombres_bloques[b]}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Predisposición previa (Cuestionario Rice)", fontsize=11)
    ax.set_ylabel("Confianza Media del Bloque (1–5)", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5, loc="lower right")

    nombre_img = f"grafico_H5A_Bloque{b}.png"
    plt.tight_layout()
    plt.savefig(nombre_img, dpi=300)
    plt.close(fig)
    print(f"✅ Gráfica generada: '{nombre_img}'")
