# -*- coding: utf-8 -*-
"""
H7 - Construccion del dataset de analisis.

Hipotesis H7: La percepcion del sujeto sobre la ROBUSTEZ de la automatizacion
se ve empeorada tras los errores.

Diseno (datos_combinados.xlsx):
  - 16 participantes, 2 sesiones: NEUTRAL (session 1) y ECOLOGICAL (session 2).
  - SATI (6 items, escala 1-5) medido por bloque:
        SATI_HIGH -> bloques 2, 3, 5     SATI_LOW -> bloque 4
  - Bloque 4 = BLOQUE DE ERRORES (todos los automation_error==1 ocurren ahi).
        => bloques 2,3 = PRE-error ; bloque 4 = DURANTE-error ; bloque 5 = POST-error
  - Item de robustez = item 5 del SATI: "The automation works robustly...".
  - Trust por trial (columna 'trust' de TRIALS), promediado por bloque.
  - Cuestionario final = 'final_trust' (8 items, 1-5); item 5 = robustez percibida.
  - 'willingness' (6 items, 1-5) como medida complementaria.
"""
import pandas as pd, numpy as np, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "..", "ATC_EXTRACTOR", "datos_combinados.xlsx")
OUT  = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

xl = pd.ExcelFile(SRC)
Q = xl.parse("QUESTIONNAIRES")
T = xl.parse("TRIALS")

SATI_ITEMS = {1:"util",2:"fiable",3:"preciso",4:"comprensible",5:"robusto",6:"confianza"}
ROB_ITEM = 5

# ---------- SATI por bloque (total e item robustez) ----------
sati = Q[Q["questionnaire"].isin(["SATI_HIGH","SATI_LOW"])].copy()
sati["block"] = sati["block"].astype(int)
sati["response"] = pd.to_numeric(sati["response"], errors="coerce")

sati_total = (sati.groupby(["participant","phase","block"])["response"].mean()
                   .rename("SATI_total").reset_index())
sati_rob = (sati[sati["item"]==ROB_ITEM]
                .groupby(["participant","phase","block"])["response"].mean()
                .rename("SATI_robustez").reset_index())
sati_block = sati_total.merge(sati_rob, on=["participant","phase","block"])

# ---------- Trust por trial -> por bloque ----------
T2 = T.copy()
T2["trust"] = pd.to_numeric(T2["trust"], errors="coerce")
T2["block"] = T2["block"].astype(int)
trust_block = (T2.dropna(subset=["trust"])
                 .groupby(["participant","phase","block"])["trust"].mean()
                 .rename("Trust").reset_index())

block = sati_block.merge(trust_block, on=["participant","phase","block"], how="left")
block = block.sort_values(["participant","phase","block"]).reset_index(drop=True)
block["error_block"] = (block["block"]==4).astype(int)
# fase respecto al error
def fase(b):
    return {2:"pre",3:"pre",4:"error",5:"post"}.get(b, "otro")
block["fase_error"] = block["block"].map(fase)
block.to_csv(os.path.join(OUT,"h7_dataset_long_bloques.csv"), index=False)

# ---------- Cuestionario final (final_trust) ----------
ft = Q[Q["questionnaire"]=="final_trust"].copy()
ft["response"] = pd.to_numeric(ft["response"], errors="coerce")
ft_items = {1:"ft_confianza",2:"ft_culpa_fallo",3:"ft_confianza_tras_fallo",
            4:"ft_capacidad",5:"ft_robustez",6:"ft_predecible",7:"ft_honesta",8:"ft_cooperativa"}
ftw = (ft.pivot_table(index=["participant","phase"], columns="item", values="response")
         .rename(columns=ft_items).reset_index())
# Total con item 2 (culpa) invertido (6 - x), pues mayor culpa = menor confianza
ftw["ft_total_raw"] = ftw[[ft_items[i] for i in range(1,9)]].mean(axis=1)
ftw["ft_total_rev2"] = ftw[[ft_items[i] for i in range(1,9) if i!=2]
                           ].sum(axis=1).add(6-ftw["ft_culpa_fallo"]).div(8)

# ---------- Willingness total ----------
wl = Q[Q["questionnaire"]=="willingness"].copy()
wl["response"] = pd.to_numeric(wl["response"], errors="coerce")
wlw = (wl.groupby(["participant","phase"])["response"].mean()
         .rename("willingness_total").reset_index())

# ---------- Errores de automatizacion por sesion ----------
T3 = T.copy(); T3["automation_error"]=pd.to_numeric(T3["automation_error"],errors="coerce")
err = (T3.assign(err=(T3["automation_error"]==1))
         .groupby(["participant","phase"])["err"].sum().rename("n_errores").reset_index())

# ---------- Dataset ANCHO participante x sesion ----------
def pick(df, col, b):
    s = df[df["block"]==b][["participant","phase",col]].rename(columns={col:f"{col}_b{b}"})
    return s
wide = ftw.merge(wlw, on=["participant","phase"]).merge(err, on=["participant","phase"])
for b in [2,3,4,5]:
    wide = wide.merge(pick(sati_block,"SATI_total",b), on=["participant","phase"], how="left")
    wide = wide.merge(pick(sati_block,"SATI_robustez",b), on=["participant","phase"], how="left")
    wide = wide.merge(pick(trust_block,"Trust",b), on=["participant","phase"], how="left")

# Agregados pre/post error (robustez y SATI total y Trust)
wide["SATI_robustez_pre"]  = wide[["SATI_robustez_b2","SATI_robustez_b3"]].mean(axis=1)
wide["SATI_robustez_post"] = wide["SATI_robustez_b5"]
wide["SATI_robustez_delta_postpre"] = wide["SATI_robustez_post"] - wide["SATI_robustez_pre"]
wide["SATI_total_pre"]  = wide[["SATI_total_b2","SATI_total_b3"]].mean(axis=1)
wide["SATI_total_post"] = wide["SATI_total_b5"]
wide["SATI_total_delta_postpre"] = wide["SATI_total_post"] - wide["SATI_total_pre"]
wide["Trust_pre"]  = wide[["Trust_b2","Trust_b3"]].mean(axis=1)
wide["Trust_post"] = wide["Trust_b5"]
wide["Trust_error"] = wide["Trust_b4"]

wide = wide.sort_values(["participant","phase"]).reset_index(drop=True)
wide.to_csv(os.path.join(OUT,"h7_dataset_wide.csv"), index=False)

print("N filas long (bloques):", len(block), "| N filas wide (part x sesion):", len(wide))
print("Participantes:", wide['participant'].nunique(), "| Sesiones:", sorted(wide['phase'].unique()))
print("\nColumnas wide:\n", list(wide.columns))
print("\nErrores por sesion (media):")
print(wide.groupby('phase')['n_errores'].agg(['mean','min','max']))
print("\nPreview wide (robustez y trust):")
cols=['participant','phase','SATI_robustez_b2','SATI_robustez_b3','SATI_robustez_b4','SATI_robustez_b5','ft_robustez','Trust_b3','Trust_b4','Trust_b5']
print(wide[cols].head(6).to_string(index=False))
