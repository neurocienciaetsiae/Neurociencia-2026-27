# -*- coding: utf-8 -*-
"""H7 - Figuras."""
import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..","outputs")
longb=pd.read_csv(os.path.join(OUT,"h7_dataset_long_bloques.csv"))
wide=pd.read_csv(os.path.join(OUT,"h7_dataset_wide.csv"))
C={"NEUTRAL":"#C44E52","ECOLOGICAL":"#4C72B0"}
def sem(s): s=s.dropna(); return s.std(ddof=1)/np.sqrt(len(s)) if len(s)>1 else np.nan

# --- Fig 1: trayectoria SATI robustez y Trust por bloque y sesion ---
fig,axes=plt.subplots(1,2,figsize=(11,4.3))
for ax,(var,titulo,ylab) in zip(axes,[("SATI_robustez","SATI · Robustez percibida (item 5)","Robustez (1-5)"),
                                       ("Trust","Confianza por trial (Trust)","Trust medio (1-5)")]):
    for ph in ["ECOLOGICAL","NEUTRAL"]:
        d=longb[longb["phase"]==ph].groupby("block")[var]
        m=d.mean(); e=d.apply(sem)
        ax.errorbar(m.index,m.values,yerr=e.values,marker="o",capsize=3,color=C[ph],label=ph.capitalize())
    ax.axvspan(3.5,4.5,color="grey",alpha=0.12)
    ax.text(4,ax.get_ylim()[0] if False else 0.5,"",ha="center")
    ax.set_title(titulo,fontsize=10); ax.set_xlabel("Bloque (4 = bloque de errores)")
    ax.set_ylabel(ylab); ax.set_xticks([2,3,4,5,6]); ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.suptitle("H7 · La robustez percibida y la confianza caen en el bloque de errores (b4)",fontsize=11,y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"fig1_trayectoria_bloques.png"),dpi=150,bbox_inches="tight")
plt.close(fig)

# --- Fig 2: interaccion sesion x fase (pre vs post) sobre SATI robustez ---
fig,ax=plt.subplots(figsize=(5.2,4.3))
for ph in ["ECOLOGICAL","NEUTRAL"]:
    sub=wide[wide["phase"]==ph]
    ys=[sub["SATI_robustez_pre"].mean(),sub["SATI_robustez_post"].mean()]
    es=[sem(sub["SATI_robustez_pre"]),sem(sub["SATI_robustez_post"])]
    ax.errorbar([0,1],ys,yerr=es,marker="o",capsize=4,color=C[ph],label=ph.capitalize())
ax.set_xticks([0,1]); ax.set_xticklabels(["PRE error\n(b2-b3)","POST error\n(b5)"])
ax.set_ylabel("SATI robustez (1-5)")
ax.set_title("Interaccion Sesion x Fase sobre robustez\n(la caida persiste solo en Neutral)",fontsize=10)
ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig2_interaccion_sesion_fase.png"),dpi=150,bbox_inches="tight"); plt.close(fig)

# --- Fig 3: medias cuestionario final por item ---
items=["ft_confianza","ft_culpa_fallo","ft_confianza_tras_fallo","ft_capacidad","ft_robustez","ft_predecible","ft_honesta","ft_cooperativa"]
lab=["1 Confianza","2 Culpa fallo(inv)","3 Confianza\ntras fallo","4 Capacidad","5 ROBUSTEZ","6 Predecible","7 Honesta","8 Cooperativa"]
m=[wide[i].mean() for i in items]; e=[sem(wide[i]) for i in items]
fig,ax=plt.subplots(figsize=(8.5,4.3))
cols=["#4C72B0"]*len(items); cols[4]="#DD8452"; cols[2]="#C44E52"
ax.bar(range(len(items)),m,yerr=e,capsize=3,color=cols)
ax.axhline(3,color="grey",ls="--",lw=0.8)
ax.set_xticks(range(len(items))); ax.set_xticklabels(lab,fontsize=8)
ax.set_ylabel("Media (1-5)"); ax.set_ylim(0,5)
ax.set_title("Cuestionario final (final_trust) · medias por item (barras=EEM)",fontsize=10)
for i,v in enumerate(m): ax.text(i,v+e[i]+0.08,f"{v:.2f}",ha="center",fontsize=8)
ax.grid(alpha=0.2,axis="y"); fig.tight_layout()
fig.savefig(os.path.join(OUT,"fig3_medias_cuestionario_final.png"),dpi=150,bbox_inches="tight"); plt.close(fig)
print("Figuras guardadas:", [f for f in os.listdir(OUT) if f.endswith(".png")])
