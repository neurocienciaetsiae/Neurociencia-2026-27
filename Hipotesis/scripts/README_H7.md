# Hipótesis H7 — Análisis estadístico

> **H7:** *La percepción del sujeto sobre la robustez de la automatización se ve empeorada tras los errores.*

Análisis realizado sobre `Hipotesis/datos_combinados.xlsx` (16 participantes, 2 sesiones por participante: **NEUTRAL** y **ECOLÓGICA**).

> **Versión con datos corregidos.** En la versión anterior del Excel combinado, la sesión neutral de P010 y P013–P016 tenía los bloques mal numerados (2, 3, 4, 4, 6 en lugar de 1–5), de modo que `Trust` quedaba sin datos en los bloques 2 y 5 de esos 5 participantes (N = 11 en las comparaciones de `Trust` post-error). Esta versión usa el Excel corregido (bloques 1–5 en los 16 participantes, errores solo en el bloque 4). Los resultados basados en SATI y en el cuestionario final **no cambian**; los de `Trust` sí, y ahora usan N = 16. Los resultados anteriores están en `outputs_antes/`.

## 1. Diseño y variables

El diseño incluye un **bloque de errores**: todos los `automation_error = 1` ocurren en el **bloque 4** de cada sesión. Por tanto:

| Bloque | 2 | 3 | **4** | 5 |
|---|---|---|---|---|
| Fase respecto al error | PRE | PRE | **ERROR** | POST |
| Cuestionario SATI | SATI_HIGH | SATI_HIGH | SATI_LOW | SATI_HIGH |

- **SATI** (6 ítems, 1–5), medido por bloque. El ítem **5 = "The automation works robustly (in difficult situations, with invalid inputs…)"** es la medida directa de *robustez percibida*.
- **Trust**: confianza declarada por *trial* (columna `trust` de TRIALS), promediada por bloque.
- **Cuestionario final** (`final_trust`, 8 ítems, 1–5). El ítem **5 = "How robust do you think the automation is?"** mide la robustez percibida al final de la sesión.
- **Willingness** (6 ítems, 1–5): disposición a usar la automatización (complementaria).

Datos completos: los 16 participantes tienen ambas sesiones, sin ítems perdidos en los cuestionarios.

> ⚠️ **Nota de diseño importante:** la exposición a errores **no está igualada** entre sesiones: NEUTRAL tuvo **5** trials con error por participante y ECOLÓGICA **3**. La comparación "neutral vs ecológica" está por tanto **confundida** con el número de errores, y las diferencias entre sesiones no pueden atribuirse limpiamente al encuadre ecológico.

---

## 2. Análisis 1 — Medias del cuestionario final (`final_trust`)

| Ítem | Media global | SD | Neutral | Ecológica |
|---|---|---|---|---|
| 1 Confianza | 3.25 | 0.80 | 3.25 | 3.25 |
| 2 Culpa por fallo (inv.) | 3.06 | 1.05 | 3.31 | 2.81 |
| **3 Confianza tras fallo** | **1.97** | 0.82 | 2.00 | 1.94 |
| 4 Capacidad | 4.03 | 0.78 | 4.00 | 4.06 |
| **5 ROBUSTEZ** | **3.31** | 0.86 | 3.50 | 3.13 |
| 6 Predecible | 3.41 | 0.98 | 3.56 | 3.25 |
| 7 Honesta | 3.59 | 0.80 | 3.50 | 3.69 |
| 8 Cooperativa | 3.50 | 0.98 | 3.31 | 3.69 |
| **TOTAL** (ítem 2 invertido) | 3.25 | 0.45 | 3.23 | 3.27 |

**Lectura:** la automatización se percibe como capaz (4.03) pero su **robustez queda en torno a la media** (3.31). El dato más llamativo y coherente con H7 es el ítem 3, *"After a failure, how much do you still trust the automation?"*, con media **1.97/5**: tras un fallo, la confianza residual es muy baja. (Tabla: `outputs/A1_medias_cuestionario_final.csv`; figura: `outputs/fig3_medias_cuestionario_final.png`.)

---

## 3. Análisis 2 — ANOVA

### 2a. Neutral vs Ecológica (medidas repetidas; cada sujeto hace ambas → t pareada)

| Variable | Neutral | Ecológica | t(15) | p | d |
|---|---|---|---|---|---|
| Final: robustez (ítem 5) | 3.50 | 3.13 | 1.25 | .232 | 0.44 |
| Final: total | 3.23 | 3.27 | −0.43 | .676 | 0.10 |
| **SATI robustez POST-error (b5)** | **2.88** | **3.44** | **−3.09** | **.007** | 0.42 |
| SATI total POST-error (b5) | 3.59 | 3.67 | −0.64 | .531 | 0.09 |
| Trust POST-error (b5) | 3.25 | 3.38 | −0.85 | .407 | 0.13 |

La diferencia entre sesiones **no** aparece en el cuestionario final, pero **sí en la robustez SATI del bloque posterior al error (b5)**: tras los errores, la robustez percibida se recupera en la sesión ecológica pero **permanece significativamente más baja en la neutral**.

### 2b. ANOVA mixto 2×2: Sesión × Fase (PRE vs POST error) — *test central de H7*

| Variable | Fase (PRE→POST) | Sesión | Interacción |
|---|---|---|---|
| **SATI robustez** | F=4.21, p=.058 | F=9.15, p=.009 | **F=4.80, p=.045** |
| SATI total | F=15.31, p=.001 | F=1.70, p=.212 | **F=18.94, p<.001** |
| Trust (trial) | F=15.17, p=.001 | F=0.31, p=.584 | **F=7.22, p=.017** |

Medias de robustez: Ecológica 3.50→3.44 (apenas baja); **Neutral 3.44→2.88 (cae)**. La **interacción significativa** indica que el deterioro *persistente* de la robustez tras el error se concentra en la sesión neutral; en la ecológica se recupera.

### 2c. Trayectoria PRE / DURANTE / POST error (RM-ANOVA 1 vía, colapsando sesiones)

| Variable | F(fase) | p | η²g | PRE | ERROR | POST |
|---|---|---|---|---|---|---|
| **SATI robustez** | 14.00 | **<.001** | .21 | 3.47 | **2.19** | 3.16 |
| SATI total | 21.56 | **<.001** | .46 | 4.19 | **2.72** | 3.63 |
| Trust (trial) | 14.79 | **<.001** | .27 | 3.94 | **2.98** | 3.31 |

Post-hoc (Holm): PRE→ERROR es una caída grande y robusta en las tres medidas (robustez: p<.001, *Hedges g*=1.24). ERROR→POST recupera parcialmente la robustez (p=.014) pero **no del todo**: PRE→POST sigue siendo marginal en robustez (p=.058) y **significativo en SATI total** (p=.003). La confianza por trial cae de forma robusta (PRE→ERROR p<.001, *g*=1.77), **no** recupera de forma significativa tras el error (ERROR→POST p=.130) y sigue por debajo del nivel previo (PRE→POST p=.003). (Figura: `outputs/fig1_trayectoria_bloques.png`.)

---

## 4. Análisis 3 — Regresión

N = 32 observaciones (16 participantes × 2 sesiones). Errores estándar robustos agrupados por participante (clúster) para respetar las medidas repetidas. `n_errores` no se usa como predictor por ser redundante con la sesión.

- **Modelo 3.1 — `ft_robustez` ~ SATI robustez (pre, b4) + Trust durante error + sesión.** Ningún predictor significativo; R²=0.10. La robustez *percibida al final* no se explica bien por la trayectoria SATI ni por la confianza durante el error.
- **Modelo 3.2 — `Trust_post` ~ Trust durante error + SATI robustez post + robustez final + sesión.** R²=0.42 (N=32). Predictores significativos: **Trust durante el error** (b=0.46, p=.043) y **SATI robustez post** (b=0.41, p=.010). La confianza tras el error depende de cómo se vivió el error y de la robustez percibida inmediatamente después; el cuestionario final no aporta.
- **Modelo 3.4 — caída de robustez (POST−PRE) ~ Trust durante error + sesión.** La sesión **Neutral** muestra una caída significativamente mayor (b=−0.49, p=.037), confirmando el resultado de la interacción 2b.
- **Modelo mixto (3.3):** la varianza del efecto aleatorio por participante es pequeña (0.095, EE=0.245) y ningún predictor es significativo, por lo que el OLS con SE-clúster es una elección razonable.

---

## 5. Conclusión sobre H7

**H7 se apoya en su versión inmediata y de forma matizada en su versión persistente:**

1. **Efecto inmediato (sólido):** la robustez percibida cae de forma grande y significativa en el bloque de errores (SATI robustez 3.47→2.19, *g*=1.24, p<.001), igual que la confianza por trial (3.94→2.98, *g*=1.77) y el SATI total. Tras un fallo, la confianza residual declarada es muy baja (ítem final 3 = 1.97/5).
2. **Efecto persistente (dependiente de la sesión):** tras el bloque de errores la robustez **se recupera en la sesión ecológica pero sigue deprimida en la neutral** (interacción Sesión×Fase p=.045; b5 neutral 2.88 vs ecológica 3.44, p=.007). El SATI total global no recupera el nivel previo en ninguna de las dos (PRE→POST p=.003).
3. **Cuestionario final:** no capta diferencias entre sesiones; la robustez final queda en la media (3.31).

### Limitaciones
- **N=16** (potencia limitada; efectos pequeños pueden pasar desapercibidos).
- **Exposición a errores no igualada** (Neutral 5 vs Ecológica 3): la mayor persistencia del deterioro en Neutral puede deberse al mayor número de errores, no al encuadre. Es el principal factor a controlar antes de interpretar las diferencias entre sesiones.
- **Orden de sesiones fijo:** todos los participantes hicieron primero la neutral y después la ecológica, así que el efecto de sesión también está confundido con el orden y con la práctica.
- **Varios contrastes sin corregir entre ellos:** solo se aplicó Holm dentro de las comparaciones por pares de la trayectoria PRE/ERROR/POST; un p = .045 con N = 16 debe leerse como indicio.

## 6. Archivos generados (`Hipotesis/`)
- `scripts/7_h7_build_dataset.py` — construye los datasets.
- `scripts/7_h7_analysis.py` — ejecuta los tres análisis.
- `scripts/7_h7_figures.py` — genera las figuras.
- `outputs/h7_dataset_long_bloques.csv`, `outputs/h7_dataset_wide.csv` — datos.
- `outputs/A1_medias_cuestionario_final.csv`, `A2a_*.csv`, `A2b_*.csv`, `A2c_*.csv`, `A3_regresiones.txt` — resultados.
- `outputs/fig1_trayectoria_bloques.png`, `fig2_interaccion_sesion_fase.png`, `fig3_medias_cuestionario_final.png` — figuras.

### Reproducir
```bash
cd Hipotesis/scripts
python 7_h7_build_dataset.py && python 7_h7_analysis.py && python 7_h7_figures.py
```
