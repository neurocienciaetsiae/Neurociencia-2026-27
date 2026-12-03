# Hipótesis H1–H7

Estructura unificada de análisis:

- `datos_combinados.xlsx` → único Excel canónico usado por los scripts.
- `scripts/` → scripts de análisis numerados por hipótesis.
- `outputs/` → resultados (tablas, Excel y figuras).

## Scripts principales

1. `1_h1_trust_anova.py`
2. `2_h2_trust_analysis.py`
3. `3_h3_gee.py`
4. `4_h4_gee.py` *(y variante `4_h4a_gee.py`)*
5. `5_h5.py`
6. `6_h6.py`
7. `7_h7_build_dataset.py` + `7_h7_analysis.py` + `7_h7_figures.py`

## Ejecución rápida

Desde la raíz del repo:

- `python Hipotesis/scripts/1_h1_trust_anova.py`
- `python Hipotesis/scripts/2_h2_trust_analysis.py`
- `python Hipotesis/scripts/3_h3_gee.py`
- `python Hipotesis/scripts/4_h4_gee.py`
- `python Hipotesis/scripts/5_h5.py`
- `python Hipotesis/scripts/6_h6.py`
- `python Hipotesis/scripts/7_h7_build_dataset.py && python Hipotesis/scripts/7_h7_analysis.py && python Hipotesis/scripts/7_h7_figures.py`
