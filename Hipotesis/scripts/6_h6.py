import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import statsmodels.formula.api as smf
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 1. CARGAR DATOS DESDE 'datos_combinados.xlsx'
# ==============================================================================
archivo = ROOT_DIR / "datos_combinados.xlsx"
df_em = pd.read_excel(archivo, sheet_name="EMOTIONS")
df_tr = pd.read_excel(archivo, sheet_name="TRIALS")

df_em.columns = df_em.columns.str.strip().str.lower()
df_tr.columns = df_tr.columns.str.strip().str.lower()

# ==============================================================================
# 2. CODIFICAR VALENCIA Y ACTIVACIÓN (HOJA 'EMOTIONS')
# ==============================================================================
# Valencia: 1 = Positiva (pleasant), 0 = Negativa (unpleasant)
df_em["Valencia_Num"] = (
    df_em["valence"].astype(str).str.strip().str.lower().map({"pleasant": 1, "unpleasant": 0})
)

# Activación: 1 = Alta (excited, stressed), 0 = Baja (relaxed, bored)
df_em["Activacion_Num"] = (
    df_em["activation"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"excited": 1, "stressed": 1, "relaxed": 0, "bored": 0})
)

# Extraer Confianza media por participante, fase y bloque (bloques 2, 3, 4 y 5)
df_auto = df_tr[df_tr["block"].isin([2, 3, 4, 5])].copy()
df_auto["trust"] = pd.to_numeric(df_auto["trust"], errors="coerce")

trust_bloque = (
    df_auto.groupby(["participant", "phase", "block"], as_index=False)["trust"]
    .mean()
    .rename(columns={"trust": "Confianza_Bloque"})
)

# Tabla maestra H6 (128 filas = 16 participantes x 2 fases x 4 bloques)
df_h6 = df_em.merge(trust_bloque, on=["participant", "phase", "block"], how="inner")
df_h6["Sujetos"] = df_h6["participant"].astype(str)
df_h6["Bloque"] = df_h6["block"].astype(int)
df_h6["Fase"] = df_h6["phase"].astype(str)

mapa_fases = {"NEUTRAL": "Neutral", "ECOLOGICAL": "Ecológica"}
df_h6["Fase_Etiqueta"] = df_h6["Fase"].str.upper().map(mapa_fases)

# Tabla descriptiva por Fase y Bloque (medias, DE y conteos)
descriptivos_bloque = (
    df_h6.groupby(["Fase", "Bloque"], as_index=False)
    .agg(
        N=("Sujetos", "count"),
        Valencia_Positiva_Prop=("Valencia_Num", "mean"),
        Valencia_DE=("Valencia_Num", "std"),
        Activacion_Alta_Prop=("Activacion_Num", "mean"),
        Activacion_DE=("Activacion_Num", "std"),
        Confianza_Media=("Confianza_Bloque", "mean"),
        Confianza_DE=("Confianza_Bloque", "std"),
    )
    .round(4)
)

# ==============================================================================
# 3. PARTE A (H6.A): ANOVA INTRASUJETOS (FASE x BLOQUE) PARA VALENCIA Y ACTIVACIÓN
# ==============================================================================
def ejecutar_anova_h6(df, var_dv):
    aov = pg.rm_anova(
        data=df,
        dv=var_dv,
        within=["Fase", "Bloque"],
        subject="Sujetos",
        detailed=True,
        correction=True,
    )
    if "SS" in aov.columns and "ddof1" in aov.columns:
        aov["MS_effect"] = aov["SS"] / aov["ddof1"]
        aov["MS_error"] = aov["MS_effect"] / aov["F"]

    posthoc = pg.pairwise_tests(
        data=df,
        dv=var_dv,
        within=["Fase", "Bloque"],
        subject="Sujetos",
        padjust="bonf",
    )
    return aov.round(4), posthoc.round(4)


aov_val, posthoc_val = ejecutar_anova_h6(df_h6, "Valencia_Num")
aov_act, posthoc_act = ejecutar_anova_h6(df_h6, "Activacion_Num")

print("=== H6.A: ANOVA VALENCIA (FASE x BLOQUE) ===")
print(aov_val)

print("\n=== H6.A: ANOVA ACTIVACIÓN (FASE x BLOQUE) ===")
print(aov_act)

# ==============================================================================
# 4. PARTE B (H6.B): REGRESIÓN LINEAL OLS (RELACIÓN ENTRE VALENCIA Y CONFIANZA)
# ==============================================================================
mod_h6b_mult = smf.ols("Confianza_Bloque ~ Valencia_Num + C(Fase)", data=df_h6).fit()
mod_h6b_simp = smf.ols("Confianza_Bloque ~ Valencia_Num", data=df_h6).fit()

print("\n=== H6.B: REGRESIÓN LINEAL SIMPLE (CONFIANZA ~ VALENCIA) ===")
print(mod_h6b_simp.summary())


def extraer_tablas_ols(modelo):
    resumen = modelo.summary()
    t_ajuste = pd.DataFrame(resumen.tables[0].data)
    t_coef = pd.DataFrame(resumen.tables[1].data[1:], columns=resumen.tables[1].data[0])
    t_supuestos = pd.DataFrame(resumen.tables[2].data)
    return t_ajuste, t_coef, t_supuestos


# ==============================================================================
# 5. EXPORTAR TODO A EXCEL ('resultados_H6_completos.xlsx')
# ==============================================================================
archivo_salida = OUTPUT_DIR / "resultados_H6_completos.xlsx"

with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
    # Pestaña 1: Datos limpios unidos (128 filas)
    df_h6[
        ["Sujetos", "Fase", "Bloque", "valence", "Valencia_Num", "activation", "Activacion_Num", "Confianza_Bloque"]
    ].to_excel(writer, sheet_name="Datos_H6_128_filas", index=False)

    # Pestaña 2: Descriptivos por Fase y Bloque
    descriptivos_bloque.to_excel(writer, sheet_name="Descriptivos_Bloque", index=False)

    # Pestaña 3: H6.A ANOVA Valencia + Post-hoc Bonferroni
    aov_val.to_excel(writer, sheet_name="H6A_ANOVA_Valencia", startrow=0, index=False)
    posthoc_val.to_excel(writer, sheet_name="H6A_ANOVA_Valencia", startrow=len(aov_val) + 3, index=False)

    # Pestaña 4: H6.A ANOVA Activación + Post-hoc Bonferroni
    aov_act.to_excel(writer, sheet_name="H6A_ANOVA_Activacion", startrow=0, index=False)
    posthoc_act.to_excel(writer, sheet_name="H6A_ANOVA_Activacion", startrow=len(aov_act) + 3, index=False)

    # Pestaña 5: H6.B Regresión Lineal Múltiple (Confianza ~ Valencia + Fase)
    t1, t2, t3 = extraer_tablas_ols(mod_h6b_mult)
    t1.to_excel(writer, sheet_name="H6B_Regresion_Multiple", startrow=0, index=False, header=False)
    t2.to_excel(writer, sheet_name="H6B_Regresion_Multiple", startrow=11, index=False)
    t3.to_excel(writer, sheet_name="H6B_Regresion_Multiple", startrow=17, index=False, header=False)

    # Pestaña 6: H6.B Regresión Lineal Simple (Confianza ~ Valencia)
    s1, s2, s3 = extraer_tablas_ols(mod_h6b_simp)
    s1.to_excel(writer, sheet_name="H6B_Regresion_Simple", startrow=0, index=False, header=False)
    s2.to_excel(writer, sheet_name="H6B_Regresion_Simple", startrow=11, index=False)
    s3.to_excel(writer, sheet_name="H6B_Regresion_Simple", startrow=16, index=False, header=False)

print(f"\n✅ Archivo '{archivo_salida}' generado con éxito en tu carpeta.")

# ==============================================================================
# 6. GENERAR GRÁFICAS DE PERFILES DEL ANOVA PARA H6.A
# ==============================================================================
sns.set_style("whitegrid")
paleta_fases = {"Neutral": "#0088CC", "Ecológica": "#E05A47"}
etiquetas_bloques = [
    "Bloque II\n(100%)",
    "Bloque III\n(100%)",
    "Bloque IV\n(50% - Fallos)",
    "Bloque V\n(100% - Recup.)",
]


def dibujar_perfil_anova(ax, var_y, titulo, ylabel, ylims, texto_stats, pos_texto):
    ax.axvspan(1.6, 2.4, color="#FEF3C7", alpha=0.75, zorder=0, label="Bloque de fallos (50%)")

    sns.pointplot(
        data=df_h6,
        x="Bloque",
        y=var_y,
        hue="Fase_Etiqueta",
        hue_order=["Neutral", "Ecológica"],
        palette=paleta_fases,
        markers=["o", "s"],
        linestyles=["-", "--"],
        errorbar="se",
        capsize=0.08,
        dodge=0.08,
        ax=ax,
    )

    ax.set_title(titulo, fontsize=12, fontweight="bold")
    ax.set_xlabel("Bloque Experimental", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(etiquetas_bloques, fontsize=9.8)
    ax.set_ylim(ylims)

    ax.text(
        pos_texto[0],
        pos_texto[1],
        texto_stats,
        transform=ax.transAxes,
        fontsize=9.5,
        verticalalignment=pos_texto[2],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.94),
    )
    ax.legend(title="Fase / Zona", frameon=True, fontsize=9, loc="lower right")


texto_val = (
    "Efecto Bloque: F(3, 45) = 8,10 (p_GG = 0,003)\n"
    "Post-hoc B.II/III vs B.IV: p_bonf = 0,016*"
)
texto_act = (
    "Efecto Bloque: F(3, 45) = 7,75 (p = 0,0003)\n"
    "Post-hoc B.II vs B.IV: p_bonf = 0,006**\n"
    "Post-hoc B.III vs B.IV: p_bonf = 0,020*"
)

# 6a. Imagen doble (Valencia + Activación juntas)
fig_h6a, axes_h6a = plt.subplots(1, 2, figsize=(13, 5.4))
dibujar_perfil_anova(
    axes_h6a[0], "Valencia_Num",
    "H6.A (1): Evolución de la Valencia Positiva",
    "Proporción de Valencia Positiva (0–1)",
    (0.35, 1.12), texto_val, (0.04, 0.14, "bottom"),
)
dibujar_perfil_anova(
    axes_h6a[1], "Activacion_Num",
    "H6.A (2): Evolución de la Alta Activación",
    "Proporción de Alta Activación (0–1)",
    (0.05, 0.90), texto_act, (0.04, 0.93, "top"),
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H6A_juntos.png", dpi=300)
plt.close(fig_h6a)

# 6b. Imagen individual de Valencia
fig_v, ax_v = plt.subplots(figsize=(6.8, 5.2))
dibujar_perfil_anova(
    ax_v, "Valencia_Num",
    "H6.A (1): Evolución de la Valencia Positiva",
    "Proporción de Valencia Positiva (0–1)",
    (0.35, 1.12), texto_val, (0.04, 0.14, "bottom"),
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H6A_Valencia.png", dpi=300)
plt.close(fig_v)

# 6c. Imagen individual de Activación
fig_a, ax_a = plt.subplots(figsize=(6.8, 5.2))
dibujar_perfil_anova(
    ax_a, "Activacion_Num",
    "H6.A (2): Evolución de la Alta Activación",
    "Proporción de Alta Activación (0–1)",
    (0.05, 0.90), texto_act, (0.04, 0.93, "top"),
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H6A_Activacion.png", dpi=300)
plt.close(fig_a)

print("✅ Gráficas H6.A generadas: 'grafico_H6A_juntos.png', 'grafico_H6A_Valencia.png' y 'grafico_H6A_Activacion.png'")

# ==============================================================================
# 7. GENERAR GRÁFICA DE REGRESIÓN PARA H6.B ('grafico_H6B.png')
# ==============================================================================
fig_b, ax_b = plt.subplots(figsize=(6.8, 5.2))

np.random.seed(42)
estilos = [
    ("NEUTRAL", "Datos Neutral", "#0088CC"),
    ("ECOLOGICAL", "Datos Ecológica", "#E05A47"),
]

for fase_cod, etiqueta, color in estilos:
    sub = df_h6[df_h6["phase"].str.upper() == fase_cod]
    jitter = np.random.uniform(-0.045, 0.045, size=len(sub))
    ax_b.scatter(
        sub["Valencia_Num"] + jitter,
        sub["Confianza_Bloque"],
        color=color,
        s=55,
        alpha=0.82,
        label=etiqueta,
    )

x_vals = np.linspace(-0.1, 1.1, 100)
y_pred = mod_h6b_simp.predict(pd.DataFrame({"Valencia_Num": x_vals}))
ax_b.plot(
    x_vals,
    y_pred,
    color="#1F2937",
    linewidth=2.5,
    label="Recta OLS Simple (N = 128)",
)

b0 = mod_h6b_simp.params["Intercept"]
b1 = mod_h6b_simp.params["Valencia_Num"]
pval = mod_h6b_simp.pvalues["Valencia_Num"]
r2 = mod_h6b_simp.rsquared
signo = "+" if b1 >= 0 else "-"
texto_p = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"

ax_b.text(
    0.04,
    0.95,
    f"Regresión Simple (N = 128):\n"
    f"y = {b0:.3f} {signo} {abs(b1):.3f}x\n"
    f"R² = {r2:.3f} | β = {b1:.3f} ({texto_p})",
    transform=ax_b.transAxes,
    fontsize=9.8,
    verticalalignment="top",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.92),
)

ax_b.set_xticks([0, 1])
ax_b.set_xticklabels(["0 (Negativa / Unpleasant)", "1 (Positiva / Pleasant)"], fontsize=10.5)
ax_b.set_xlim(-0.25, 1.25)
ax_b.set_ylim(0.9, 5.95)
ax_b.set_title("H6.B: Valencia Emocional vs. Confianza en el Bloque", fontsize=12, fontweight="bold")
ax_b.set_xlabel("Valencia Emocional (Hoja EMOTIONS)", fontsize=11)
ax_b.set_ylabel("Confianza Media del Bloque (1–5)", fontsize=11)
ax_b.legend(frameon=True, fontsize=9.5, loc="upper right")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grafico_H6B.png", dpi=300)
plt.close(fig_b)

print("✅ Gráfica H6.B generada: 'grafico_H6B.png'")
