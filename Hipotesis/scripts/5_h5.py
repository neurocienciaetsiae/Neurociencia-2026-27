import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 1. CARGAR DATOS Y CONSTRUIR LA TABLA MAESTRA DE 32 FILAS (16 SUJETOS x 2 FASES)
# ==============================================================================
archivo = ROOT_DIR / "datos_combinados.xlsx"
df_trials = pd.read_excel(archivo, sheet_name="TRIALS")
df_quest = pd.read_excel(archivo, sheet_name="QUESTIONNAIRES")

df_trials.columns = df_trials.columns.str.strip().str.lower()
df_quest.columns = df_quest.columns.str.strip().str.lower()

# Confianza media global (Bloques automatizados 2, 3, 4 y 5)
df_auto = df_trials[df_trials["block"].isin([2, 3, 4, 5])].copy()
df_auto["trust"] = pd.to_numeric(df_auto["trust"], errors="coerce")

conf_global = (
    df_auto.groupby(["participant", "phase"], as_index=False)["trust"]
    .mean()
    .rename(columns={"trust": "Confianza_Media"})
)

# Caída de confianza (Bloque III - Bloque IV)
conf_bloques = df_auto.pivot_table(
    index=["participant", "phase"],
    columns="block",
    values="trust",
    aggfunc="mean",
).reset_index()

conf_bloques["Caida_III_IV"] = conf_bloques[3] - conf_bloques[4]
conf_bloques = conf_bloques[["participant", "phase", 3, 4, "Caida_III_IV"]].rename(
    columns={3: "Trust_B3", 4: "Trust_B4"}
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

df_h5 = predisposicion.merge(conf_global, on=["participant", "phase"], how="inner")
df_h5 = df_h5.merge(conf_bloques, on=["participant", "phase"], how="inner")

# ==============================================================================
# 2. AJUSTAR LOS MODELOS DE REGRESIÓN LINEAL SIMPLE (N = 32)
# ==============================================================================
mod_h5a = smf.ols("Confianza_Media ~ Predisposicion", data=df_h5).fit()
mod_h5b = smf.ols("Caida_III_IV ~ Predisposicion", data=df_h5).fit()

print("================ H5.A: REGRESIÓN SIMPLE ================")
print(mod_h5a.summary())
print("\n================ H5.B: REGRESIÓN SIMPLE ================")
print(mod_h5b.summary())


def extraer_tablas_ols(modelo):
    resumen = modelo.summary()
    t_ajuste = pd.DataFrame(resumen.tables[0].data)
    t_coef = pd.DataFrame(resumen.tables[1].data[1:], columns=resumen.tables[1].data[0])
    t_supuestos = pd.DataFrame(resumen.tables[2].data)
    return t_ajuste, t_coef, t_supuestos


# ==============================================================================
# 3. EXPORTAR EL EXCEL COMPLETO ('resultados_H5_completos.xlsx')
# ==============================================================================
archivo_salida = OUTPUT_DIR / "resultados_H5_completos.xlsx"

with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
    df_h5.to_excel(writer, sheet_name="Datos_32_filas", index=False)

    t1, t2, t3 = extraer_tablas_ols(mod_h5a)
    t1.to_excel(writer, sheet_name="H5a_Confianza_Simple", startrow=0, index=False, header=False)
    t2.to_excel(writer, sheet_name="H5a_Confianza_Simple", startrow=11, index=False)
    t3.to_excel(writer, sheet_name="H5a_Confianza_Simple", startrow=16, index=False, header=False)

    c1, c2, c3 = extraer_tablas_ols(mod_h5b)
    c1.to_excel(writer, sheet_name="H5b_Caida_Simple", startrow=0, index=False, header=False)
    c2.to_excel(writer, sheet_name="H5b_Caida_Simple", startrow=11, index=False)
    c3.to_excel(writer, sheet_name="H5b_Caida_Simple", startrow=16, index=False, header=False)

print(f"\n✅ Excel generado: '{archivo_salida}'")

# ==============================================================================
# 4. GENERAR LAS GRÁFICAS SIN SOMBREADO (UNA ÚNICA RECTA OLS SIMPLE)
# ==============================================================================
sns.set_style("whitegrid")
x_vals = np.linspace(df_h5["Predisposicion"].min(), df_h5["Predisposicion"].max(), 100)


def dibujar_panel_simple(ax, mod, var_y, titulo, ylabel, es_caida=False):
    # Puntos diferenciados visualmente por fase, ajustados con una única recta OLS
    estilos = [
        ("NEUTRAL", "Datos Neutral", "#0088CC"),
        ("ECOLOGICAL", "Datos Ecológica", "#E05A47"),
    ]
    for fase_cod, etiqueta, color in estilos:
        sub = df_h5[df_h5["phase"].str.upper() == fase_cod]
        ax.scatter(
            sub["Predisposicion"],
            sub[var_y],
            color=color,
            s=65,
            alpha=0.88,
            label=etiqueta,
        )

    df_pred = pd.DataFrame({"Predisposicion": x_vals})
    y_pred = mod.predict(df_pred)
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

    if es_caida:
        ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_ylim(-0.55, 3.85)
    else:
        ax.set_ylim(1.0, 5.2)

    ax.set_title(titulo, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predisposición previa (Cuestionario Rice)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")


# A) Imagen individual para H5.A
fig_a, ax_a = plt.subplots(figsize=(6.8, 5.2))
dibujar_panel_simple(
    ax_a,
    mod_h5a,
    "Confianza_Media",
    "H5.A: Predisposición vs. Confianza Media",
    "Confianza Media (Bloques II–V)",
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H5A.png", dpi=300)
plt.close(fig_a)

# B) Imagen individual para H5.B
fig_b, ax_b = plt.subplots(figsize=(6.8, 5.2))
dibujar_panel_simple(
    ax_b,
    mod_h5b,
    "Caida_III_IV",
    "H5.B: Predisposición vs. Caída (B.III – B.IV)",
    "Caída de Confianza (B.III – B.IV)",
    es_caida=True,
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H5B.png", dpi=300)
plt.close(fig_b)

print("✅ Imágenes generadas: 'grafico_H5A.png' y 'grafico_H5B.png'")
