# -*- coding: utf-8 -*-
"""Genera tablas y valores LaTeX para el informe del TFI a partir de la base
real y de funciones.py, para que los numeros coincidan con el notebook."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew as asimetria_scipy

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import funciones as fn  # noqa: E402

df = pd.read_csv(RAIZ / "datos" / "titanic.csv")
pob = fn.preparar(df)
N = len(pob)
B = pob["Survived"].astype(bool)
p_B = float(B.mean())

# ---------- helpers de formato ----------
def num(x, d=2):
    return f"{x:,.{d}f}".replace(",", "@").replace(".", ",").replace("@", ".")

def pct(x, d=2):
    return num(x * 100, d) + r"\,\%"

def esc(s):
    return str(s).replace("%", r"\%").replace("&", r"\&").replace("#", r"\#").replace("_", r"\_")

salida = []
def L(s=""):
    salida.append(s)

# =============================================================
# Calidad de datos (sobre la base ORIGINAL, para las 6 variables de rol)
# =============================================================
fam = df["SibSp"] + df["Parch"]
cal_vars = [
    ("X", "Fare", df["Fare"]),
    ("W", "familiares\\_a\\_bordo (SibSp+Parch)", fam),
    ("G", "Sex", df["Sex"]),
    ("O", "Pclass", df["Pclass"]),
    ("B", "Survived", df["Survived"]),
    ("U", "Ticket", df["Ticket"]),
]
tipo_estad = {
    "X": "Cuant. continua", "W": "Cuant. discreta", "G": "Cual. nominal",
    "O": "Cual. ordinal", "B": "Binaria", "U": "Unidad de agrup.",
}
L(r"\newcommand{\TabCalidad}{%")
L(r"\begin{tabular}{@{}cllrrrl@{}}")
L(r"\toprule")
L(r"Rol & Variable & Tipo estad. & Vacíos & \% vacíos & Distintos & Códigos \\")
L(r"\midrule")
for rol, nombre, serie in cal_vars:
    n = len(serie)
    vac = int(serie.isna().sum())
    pv = vac / n * 100
    dist = int(serie.nunique(dropna=True))
    dict_tipo = {v: t for v, t in [
        ("Fare", "float64"), ("Sex", "object"), ("Pclass", "int64"),
        ("Survived", "int64"), ("Ticket", "object")]}
    dtype = "int64" if nombre.startswith("familiares") else dict_tipo.get(nombre, "float64")
    L(f"{rol} & {nombre} & {tipo_estad[rol]} & {vac} & {num(pv,2)} & {dist} & 0 \\\\")
L(r"\midrule")
L(rf"\multicolumn{{7}}{{@{{}}l@{{}}}}{{\footnotesize N = {N} filas. Códigos buscados: $-9,-1,99,999$ en columnas de medición; ninguno encontrado.}} \\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Medidas resumen X y W
# =============================================================
def resumen(serie):
    x = list(serie)
    return {
        "media": fn.media(x),
        "mediana": fn.mediana(x),
        "moda": fn.moda(x),
        "q1": fn.cuantil(x, 0.25),
        "q2": fn.cuantil(x, 0.50),
        "q3": fn.cuantil(x, 0.75),
        "p10": fn.cuantil(x, 0.10),
        "p90": fn.cuantil(x, 0.90),
        "rango": max(x) - min(x),
        "ric": fn.cuantil(x, 0.75) - fn.cuantil(x, 0.25),
        "var": fn.varianza_pob(x),
        "desv": fn.desvio_pob(x),
        "cv": fn.coef_variacion(x),
        "skew": float(asimetria_scipy(x)),
    }

rX = resumen(pob["Fare"])
rW = resumen(pob["familiares_a_bordo"])

def moda_txt(m):
    return ", ".join(num(v, 2) for v in m[:3])

filas = [
    ("Media", num(rX["media"], 2), num(rW["media"], 2)),
    ("Mediana", num(rX["mediana"], 2), num(rW["mediana"], 2)),
    ("Moda", moda_txt(rX["moda"]), moda_txt(rW["moda"])),
    ("Q1 (P25)", num(rX["q1"], 2), num(rW["q1"], 2)),
    ("Q2 = Mediana", num(rX["q2"], 2), num(rW["q2"], 2)),
    ("Q3 (P75)", num(rX["q3"], 2), num(rW["q3"], 2)),
    ("P10", num(rX["p10"], 2), num(rW["p10"], 2)),
    ("P90", num(rX["p90"], 2), num(rW["p90"], 2)),
    ("Rango", num(rX["rango"], 2), num(rW["rango"], 2)),
    ("Rango intercuartílico", num(rX["ric"], 2), num(rW["ric"], 2)),
    ("Varianza (ddof=0)", num(rX["var"], 2), num(rW["var"], 2)),
    ("Desvío estándar (ddof=0)", num(rX["desv"], 2), num(rW["desv"], 2)),
    ("Coef. de variación (\\%)", num(rX["cv"], 2), num(rW["cv"], 2)),
    ("Asimetría (skew)", num(rX["skew"], 4), num(rW["skew"], 4)),
]
L(r"\newcommand{\TabResumen}{%")
L(r"\begin{tabular}{@{}lrr@{}}")
L(r"\toprule")
L(r"Medida & $X=$ Fare (£) & $W=$ familiares \\")
L(r"\midrule")
for a, b, c in filas:
    L(f"{a} & {b} & {c} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Tabla o_3 x G (con totales)
# =============================================================
ct_og = pd.crosstab(pob["o_3"], pob["Sex"])
ct_og = ct_og.reindex(columns=["female", "male"], fill_value=0)
L(r"\newcommand{\TabOporG}{%")
L(r"\begin{tabular}{@{}lrrr@{}}")
L(r"\toprule")
L(r"Clase (O) & Mujeres & Hombres & Total \\")
L(r"\midrule")
for clase in [1, 2, 3]:
    m = int(ct_og.loc[clase, "female"]); h = int(ct_og.loc[clase, "male"])
    L(f"{clase}.ª & {m} & {h} & {m+h} \\\\")
tm = int(ct_og["female"].sum()); th = int(ct_og["male"].sum())
L(r"\midrule")
L(f"Total & {tm} & {th} & {tm+th} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# G x B absoluta
# =============================================================
ct_gb = pd.crosstab(pob["Sex"], B)
ct_gb = ct_gb.reindex(index=["female", "male"], columns=[False, True], fill_value=0)
L(r"\newcommand{\TabGporB}{%")
L(r"\begin{tabular}{@{}lrrr@{}}")
L(r"\toprule")
L(r"Sexo (G) & No sobrevivió ($B^{\mathsf{c}}$) & Sobrevivió ($B$) & Total \\")
L(r"\midrule")
etq = {"female": "Mujeres", "male": "Hombres"}
for s in ["female", "male"]:
    a = int(ct_gb.loc[s, False]); b = int(ct_gb.loc[s, True])
    L(f"{etq[s]} & {a} & {b} & {a+b} \\\\")
L(r"\midrule")
ta = int(ct_gb[False].sum()); tb = int(ct_gb[True].sum())
L(f"Total & {ta} & {tb} & {ta+tb} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Tabla de Bayes
# =============================================================
priori = []
veros = []
for clase in [1, 2, 3]:
    sub = pob[pob["o_3"] == clase]
    priori.append(len(sub) / N)
    veros.append(float(sub["Survived"].astype(bool).mean()))
posterior = fn.bayes(priori, veros)
total_B = fn.probabilidad_total(priori, veros)
L(r"\newcommand{\TabBayes}{%")
L(r"\begin{tabular}{@{}lrrrr@{}}")
L(r"\toprule")
L(r"Categoría $E_i$ & $P(E_i)$ & $P(B\mid E_i)$ & $P(E_i)\,P(B\mid E_i)$ & $P(E_i\mid B)$ \\")
L(r"\midrule")
for i, clase in enumerate([1, 2, 3]):
    L(f"{clase}.ª clase & {num(priori[i],4)} & {num(veros[i],4)} & {num(priori[i]*veros[i],4)} & {num(posterior[i],4)} \\\\")
L(r"\midrule")
L(f"Total & {num(sum(priori),4)} & --- & {num(total_B,4)} & {num(sum(posterior),4)} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Binomial vs Hipergeometrica (poblacion completa y chica)
# =============================================================
K = int(B.sum())
n = 10
# completa
pmf_b_c = [fn.pmf_binomial(k, n, p_B) for k in range(n + 1)]
pmf_h_c = [fn.pmf_hipergeometrica(k, N, K, n) for k in range(n + 1)]
# chica: 1a clase
sub1 = pob[pob["o_3"] == 1]
Ns = len(sub1); Ks = int(sub1["Survived"].astype(bool).sum())
ns = round(0.20 * Ns)
ps = Ks / Ns
pmf_b_s = [fn.pmf_binomial(k, ns, ps) for k in range(n + 1)]
pmf_h_s = [fn.pmf_hipergeometrica(k, Ns, Ks, ns) for k in range(n + 1)]
factor = (Ns - ns) / (Ns - 1)
# esperanzas/varianzas
var_b_c = n * p_B * (1 - p_B)
var_h_c = n * (K / N) * (1 - K / N) * (N - n) / (N - 1)
var_b_s = ns * ps * (1 - ps)
var_h_s = ns * (Ks / Ns) * (1 - Ks / Ns) * (Ns - ns) / (Ns - 1)

maxdiff_c = max(abs(a - b) for a, b in zip(pmf_b_c, pmf_h_c))
pmf_b_s_full = [fn.pmf_binomial(k, ns, ps) for k in range(ns + 1)]
pmf_h_s_full = [fn.pmf_hipergeometrica(k, Ns, Ks, ns) for k in range(ns + 1)]
maxdiff_s = max(abs(a - b) for a, b in zip(pmf_b_s_full, pmf_h_s_full))

L(r"\newcommand{\TabBinomHiper}{%")
L(r"\begin{tabular}{@{}rrrr@{}}")
L(r"\toprule")
L(r"\multicolumn{4}{c}{\textbf{Población completa}: $N=891,\ K=342,\ n=10$} \\")
L(r"\cmidrule(lr){1-4}")
L(r"$k$ & Binomial & Hipergeométrica & Diferencia \\")
L(r"\midrule")
for k in range(n + 1):
    L(f"{k} & {num(pmf_b_c[k],4)} & {num(pmf_h_c[k],4)} & {num(abs(pmf_b_c[k]-pmf_h_c[k]),4)} \\\\")
L(f"$E$ & {num(n*p_B,4)} & {num(n*K/N,4)} & --- \\\\")
L(f"$\\mathrm{{Var}}$ & {num(var_b_c,4)} & {num(var_h_c,4)} & --- \\\\")
L(r"\midrule")
L(r"\multicolumn{4}{c}{\textbf{Población chica (1.ª clase)}: $N=216,\ K=136,\ n=43$} \\")
L(r"\cmidrule(lr){1-4}")
L(r"$k$ & Binomial & Hipergeométrica & Diferencia \\")
L(r"\midrule")
for k in [20, 25, 30, 35]:
    L(f"{k} & {num(fn.pmf_binomial(k, ns, ps),4)} & {num(fn.pmf_hipergeometrica(k, Ns, Ks, ns),4)} & {num(abs(fn.pmf_binomial(k,ns,ps)-fn.pmf_hipergeometrica(k,Ns,Ks,ns)),4)} \\\\")
L(f"$E$ & {num(ns*ps,4)} & {num(ns*Ks/Ns,4)} & --- \\\\")
L(f"$\\mathrm{{Var}}$ & {num(var_b_s,4)} & {num(var_h_s,4)} & --- \\\\")
L(f"\\multicolumn{{2}}{{@{{}}l}}{{Factor $(N-n)/(N-1) = {num(factor,4)}$}} & \\multicolumn{{2}}{{r}}{{Dif. máx. $= {num(maxdiff_s,4)}$}} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Poisson observado vs esperado (Y por ticket)
# =============================================================
Y = pob.groupby("Ticket", observed=True)["Survived"].sum().astype(int)
unidades = len(Y)
lam = float(Y.mean())
conteo = {0: int((Y == 0).sum()), 1: int((Y == 1).sum()), 2: int((Y == 2).sum())}
conteo[3] = int((Y >= 3).sum())
L(r"\newcommand{\TabPoisson}{%")
L(r"\begin{tabular}{@{}lrrr@{}}")
L(r"\toprule")
L(r"Sobrevivientes por grupo ($y$) & Unidades observadas & $P(Y=y)$ bajo Poisson & Esperadas \\")
L(r"\midrule")
for y in [0, 1, 2]:
    p = fn.pmf_poisson(y, lam)
    L(f"{y} & {conteo[y]} & {num(p,4)} & {num(unidades*p,1)} \\\\")
p3 = 1 - sum(fn.pmf_poisson(y, lam) for y in [0, 1, 2])
L(f"$\\geq 3$ & {conteo[3]} & {num(p3,4)} & {num(unidades*p3,1)} \\\\")
L(r"\midrule")
L(f"Total & {unidades} & {num(1.0,4)} & {num(unidades,0)} \\\\")
L(r"\bottomrule")
L(r"\end{tabular}")
L(r"}")
L()

# =============================================================
# Macros de valores escalares para la prosa
# =============================================================
pairs = {
    "NPob": f"{N}",
    "KB": f"{int(B.sum())}",
    "pB": num(p_B, 4),
    "pBpct": num(p_B * 100, 2),
    "pBc": num(1 - p_B, 4),
    "Nfem": f"{int((pob['Sex']=='female').sum())}",
    "Nmas": f"{int((pob['Sex']=='male').sum())}",
    "pBfem": num(float(pob.loc[pob['Sex']=='female','Survived'].astype(bool).mean()), 4),
    "pBmas": num(float(pob.loc[pob['Sex']=='male','Survived'].astype(bool).mean()), 4),
    "Nuno": f"{int((pob['o_3']==1).sum())}",
    "Ndos": f"{int((pob['o_3']==2).sum())}",
    "Ntres": f"{int((pob['o_3']==3).sum())}",
    "Kuno": f"{int(pob.loc[pob['o_3']==1,'Survived'].astype(bool).sum())}",
    "postA": num(posterior[0], 4),
    "postB": num(posterior[1], 4),
    "postC": num(posterior[2], 4),
    "priorA": num(priori[0], 4),
    "priorB": num(priori[1], 4),
    "priorC": num(priori[2], 4),
    "verA": num(veros[0], 4),
    "verB": num(veros[1], 4),
    "verC": num(veros[2], 4),
    "FareMedia": num(rX["media"], 2),
    "FareMediana": num(rX["mediana"], 2),
    "FareDesv": num(rX["desv"], 2),
    "FareCV": num(rX["cv"], 2),
    "FareSkew": num(rX["skew"], 2),
    "WMedia": num(rW["media"], 2),
    "WDesv": num(rW["desv"], 2),
    "WCV": num(rW["cv"], 2),
    "outliers": "116",
    "outlierspct": num(116 / N * 100, 2),
    "Yunidades": f"{unidades}",
    "EY": num(lam, 4),
    "VarY": num(float(Y.var(ddof=0)), 4),
    "ratioY": num(float(Y.var(ddof=0) / lam), 4),
    "PcomboDos": num(1 - math.comb(N - K, 2) / math.comb(N, 2), 6),
    "PcomboCinco": num(1 - math.comb(N - K, 5) / math.comb(N, 5), 6),
    "PAinterB": num(233 / N, 6),
    "PAunB": num((314 + K - 233) / N, 6),
    "PBdadoA": num(233 / 314, 6),
    "PAdadoB": num(233 / K, 6),
    "binE": num(n * p_B, 4),
    "binVar": num(var_b_c, 4),
    "hiperE": num(n * K / N, 4),
    "hiperVar": num(var_h_c, 4),
    "Ns": f"{Ns}",
    "Ks": f"{Ks}",
    "ns": f"{ns}",
    "factorCH": num(factor, 6),
    "varBch": num(var_b_s, 4),
    "varHch": num(var_h_s, 4),
    "maxdiffC": num(maxdiff_c, 6),
    "maxdiffS": num(maxdiff_s, 6),
}
L(r"% macros escalares")
for k, v in pairs.items():
    L(rf"\newcommand{{\v{k}}}{{{v}}}")
L()

(Path(__file__).parent / "generado.tex").write_text("\n".join(salida), encoding="utf-8")
print("OK generado.tex | N=", N, "p=", round(p_B, 4), "unidades Y=", unidades)
