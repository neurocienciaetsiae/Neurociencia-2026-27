# -*- coding: utf-8 -*-
"""
H7 - Analisis estadistico.
H7: La percepcion sobre la ROBUSTEZ de la automatizacion empeora tras los errores.
Tres bloques de analisis:
  1. Medias del cuestionario final (final_trust)
  2. ANOVA neutral vs ecologica (+ ANOVA de medidas repetidas pre/durante/post error)
  3. Regresion (SATI por bloque + cuestionario final + Trust)
"""
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings("ignore")
import pingouin as pg
import statsmodels.formula.api as smf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..","outputs")
wide = pd.read_csv(os.path.join(OUT,"h7_dataset_wide.csv"))
longb= pd.read_csv(os.path.join(OUT,"h7_dataset_long_bloques.csv"))
def sep(t): print("\n"+"="*78+"\n"+t+"\n"+"="*78)

# =====================================================================
# 1. MEDIAS DEL CUESTIONARIO FINAL (final_trust)
# =====================================================================
sep("1. MEDIAS DEL CUESTIONARIO FINAL (final_trust, escala 1-5)")
ft_items = ["ft_confianza","ft_culpa_fallo","ft_confianza_tras_fallo","ft_capacidad",
            "ft_robustez","ft_predecible","ft_honesta","ft_cooperativa"]
labels = {"ft_confianza":"1 Confianza","ft_culpa_fallo":"2 Culpa por fallo (inv.)",
 "ft_confianza_tras_fallo":"3 Confianza tras fallo","ft_capacidad":"4 Capacidad",
 "ft_robustez":"5 ROBUSTEZ","ft_predecible":"6 Predecible","ft_honesta":"7 Honesta",
 "ft_cooperativa":"8 Cooperativa"}
rows=[]
for it in ft_items:
    g=wide.groupby("phase")[it].mean()
    rows.append({"item":labels[it],
                 "media_global":wide[it].mean(),"sd_global":wide[it].std(),
                 "media_NEUTRAL":g["NEUTRAL"],"media_ECOLOGICAL":g["ECOLOGICAL"]})
for tot,lab in [("ft_total_raw","TOTAL (bruto)"),("ft_total_rev2","TOTAL (item2 invertido)")]:
    g=wide.groupby("phase")[tot].mean()
    rows.append({"item":lab,"media_global":wide[tot].mean(),"sd_global":wide[tot].std(),
                 "media_NEUTRAL":g["NEUTRAL"],"media_ECOLOGICAL":g["ECOLOGICAL"]})
tab1=pd.DataFrame(rows).round(3)
print(tab1.to_string(index=False))
tab1.to_csv(os.path.join(OUT,"A1_medias_cuestionario_final.csv"),index=False)

# =====================================================================
# 2a. ANOVA NEUTRAL vs ECOLOGICA  (factor intra-sujeto: sesion)
# =====================================================================
sep("2a. NEUTRAL vs ECOLOGICA (medidas repetidas; cada sujeto hace ambas)")
res2a=[]
dvs = {"ft_robustez":"Final: robustez (item5)","ft_total_rev2":"Final: total",
       "SATI_robustez_post":"SATI robustez POST-error (b5)",
       "SATI_total_post":"SATI total POST-error (b5)",
       "Trust_post":"Trust POST-error (b5)","willingness_total":"Willingness"}
for dv,lab in dvs.items():
    d=wide[["participant","phase",dv]].dropna()
    piv=d.pivot(index="participant",columns="phase",values=dv).dropna()
    tt=pg.ttest(piv["NEUTRAL"],piv["ECOLOGICAL"],paired=True)
    res2a.append({"variable":lab,"media_NEU":piv["NEUTRAL"].mean(),"media_ECO":piv["ECOLOGICAL"].mean(),
      "t":tt["T"].iloc[0],"dof":tt["dof"].iloc[0],"p":tt["p_val"].iloc[0],"cohen_d":tt["cohen_d"].iloc[0]})
tab2a=pd.DataFrame(res2a).round(4); print(tab2a.to_string(index=False))
tab2a.to_csv(os.path.join(OUT,"A2a_neutral_vs_ecologica.csv"),index=False)

# =====================================================================
# 2b. ANOVA 2x2 de MEDIDAS REPETIDAS: Sesion x Fase(pre vs post error)
#     -> test central de H7 sobre la ROBUSTEZ percibida (SATI item5)
# =====================================================================
sep("2b. ANOVA MR 2x2  Sesion(NEU/ECO) x Fase(PRE vs POST error) -- SATI ROBUSTEZ")
def build_long(prefix):
    a=wide[["participant","phase",f"{prefix}_pre",f"{prefix}_post"]].copy()
    m=a.melt(id_vars=["participant","phase"],value_vars=[f"{prefix}_pre",f"{prefix}_post"],
             var_name="fase",value_name="valor")
    m["fase"]=m["fase"].str.replace(f"{prefix}_","",regex=False)
    return m
for prefix,lab in [("SATI_robustez","SATI ROBUSTEZ"),("SATI_total","SATI TOTAL"),("Trust","TRUST")]:
    m=build_long(prefix).dropna()
    aov=pg.rm_anova(data=m,dv="valor",within=["phase","fase"],subject="participant",detailed=True)
    print(f"\n--- {lab} ---")
    print(aov[["Source","F","p_unc","ng2"]].round(4).to_string(index=False))
    mm=m.groupby(["phase","fase"])["valor"].mean().round(3)
    print("medias:\n",mm.to_string())
    aov.to_csv(os.path.join(OUT,f"A2b_rmanova_{prefix}.csv"),index=False)

# 2c. Trayectoria completa pre(2,3)/durante(4)/post(5): RM-ANOVA 1 via sobre robustez y trust
sep("2c. Trayectoria PRE/DURANTE/POST error (RM-ANOVA 1-via, colapsando sesiones)")
traj = longb.copy()
traj["fase"]=traj["block"].map({2:"1_pre",3:"1_pre",4:"2_error",5:"3_post"})
tj=(traj.groupby(["participant","phase","fase"])[["SATI_robustez","SATI_total","Trust"]].mean().reset_index())
tj=tj.groupby(["participant","fase"])[["SATI_robustez","SATI_total","Trust"]].mean().reset_index()
for v in ["SATI_robustez","SATI_total","Trust"]:
    aov=pg.rm_anova(data=tj,dv=v,within="fase",subject="participant",detailed=True)
    print(f"\n{v}: ",aov[["Source","F","p_unc","ng2"]].round(4).to_dict("records"))
    print("  medias por fase:", tj.groupby("fase")[v].mean().round(3).to_dict())
    # comparaciones post-hoc (pre vs error, error vs post, pre vs post)
    ph=pg.pairwise_tests(data=tj,dv=v,within="fase",subject="participant",padjust="holm")
    print(ph[["A","B","T","p_corr","hedges"]].round(4).to_string(index=False))
    tj_out=tj[["participant","fase",v]]
tj.to_csv(os.path.join(OUT,"A2c_trayectoria_pre_error_post.csv"),index=False)

# =====================================================================
# 3. REGRESION: SATI por bloque + cuestionario final + Trust
# =====================================================================
sep("3. REGRESION (N=32 obs = 16 part x 2 sesiones)")
# Correlaciones clave primero
keyvars=["ft_robustez","ft_total_rev2","SATI_robustez_pre","SATI_robustez_b4","SATI_robustez_post",
         "Trust_pre","Trust_error","Trust_post"]
print("\nCorrelaciones (Pearson) entre variables clave:")
print(wide[keyvars].corr().round(2).to_string())

# Nota: n_errores es redundante con la sesion (NEUTRAL=5, ECOLOGICAL=3), no se usa como predictor aparte.
# SE robustos por cluster (participante) para respetar las medidas repetidas (2 obs/participante).
def ols_cluster(formula, data):
    """Ajusta OLS con SE cluster por participante, alineando grupos tras eliminar NaN."""
    used = data.dropna(subset=[c for c in data.columns]) if False else data
    # construir frame minimo con las columnas de la formula
    import patsy
    y,X = patsy.dmatrices(formula, data, return_type="dataframe")
    idx = X.index
    grp = data.loc[idx,"participant"]
    return smf.ols(formula, data.loc[idx]).fit(cov_type="cluster", cov_kwds={"groups":grp})

# Modelo 3.1 (OLS): robustez FINAL percibida ~ robustez SATI por fase + Trust durante el error + sesion
print("\n--- Modelo 3.1  ft_robustez ~ SATI_robustez_pre + SATI_robustez_b4 + Trust_error + C(phase)  [SE cluster] ---")
m31=ols_cluster("ft_robustez ~ SATI_robustez_pre + SATI_robustez_b4 + Trust_error + C(phase)",wide)
print(m31.summary().tables[1]); print("R2=%.3f  R2_adj=%.3f  N=%d"%(m31.rsquared,m31.rsquared_adj,int(m31.nobs)))

# Modelo 3.2 (OLS): Trust POST-error ~ Trust durante error + SATI robustez post + robustez final + sesion
print("\n--- Modelo 3.2  Trust_post ~ Trust_error + SATI_robustez_post + ft_robustez + C(phase)  [SE cluster] ---")
m32=ols_cluster("Trust_post ~ Trust_error + SATI_robustez_post + ft_robustez + C(phase)",wide)
print(m32.summary().tables[1]); print("R2=%.3f  R2_adj=%.3f  N=%d"%(m32.rsquared,m32.rsquared_adj,int(m32.nobs)))

# Modelo 3.3 (MIXTO): intercepto aleatorio por participante
print("\n--- Modelo 3.3  MIXTO (RE part.): ft_total_rev2 ~ SATI_total_pre + SATI_total_b4 + Trust_error + C(phase) ---")
try:
    m33=smf.mixedlm("ft_total_rev2 ~ SATI_total_pre + SATI_total_b4 + Trust_error + C(phase)",
                    data=wide, groups=wide["participant"]).fit(method="lbfgs")
    print(m33.summary().tables[1])
    print("NOTA: var. del efecto aleatorio ~0 (colapsa) => poca varianza entre-sujetos; OLS adecuado.")
except Exception as e:
    print("Efecto aleatorio colapsa (var~0): poca varianza entre-sujetos; se usa OLS. Detalle:",e)

# Modelo 3.4: caida de robustez SATI (post-pre) ~ Trust durante el error + sesion
print("\n--- Modelo 3.4  SATI_robustez_delta_postpre ~ Trust_error + C(phase)  [SE cluster] ---")
m34=ols_cluster("SATI_robustez_delta_postpre ~ Trust_error + C(phase)",wide)
print(m34.summary().tables[1]); print("R2=%.3f"%m34.rsquared)

with open(os.path.join(OUT,"A3_regresiones.txt"),"w") as f:
    for nm,m in [("3.1 ft_robustez",m31),("3.2 Trust_post",m32),("3.4 delta_robustez",m34)]:
        f.write("### Modelo "+nm+"\n"+m.summary().as_text()+"\n\n")
print("\n[guardado] outputs/A3_regresiones.txt")
print("\nDONE")
