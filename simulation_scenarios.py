"""
Scénarios d'optimisation (chapitre 6) — données SIMULÉES.

Principe : on rejoue exactement le générateur de pipeline.py (même graine, mêmes tirages) en conservant
les composantes de la durée, puis on recalcule la durée sous des règles de fonctionnement modifiées
(mêmes tirages aléatoires pour tous les scénarios : seule la règle change).
ATTENTION : les effets étant introduits par construction dans la simulation, ces scénarios illustrent
la démarche d'évaluation « what-if » ; ils ne prouvent aucun gain réel.
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")                      # rendu dans des fichiers PNG
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
SEED, N = 2024, 10000
SEUIL = 8.0
rng = np.random.default_rng(SEED)

# ---- rejeu EXACT de la génération de pipeline.py (mêmes appels, même ordre) ----
prenoms = ["Awa","Moussa","Fatou","Ibrahima","Aminata","Cheikh","Khady","Ousmane","Mariama","Abdou",
           "Sokhna","Mamadou","Ndeye","Modou","Astou","Babacar","Coumba","Alioune","Rokhaya","Samba"]
noms = ["Diop","Ndiaw","Fall","Sow","Ba","Gueye","Sarr","Diallo","Mbaye","Cisse","Faye","Ndoye","Kane","Sy","Thiam"]
def noms_uniques(n, seed):
    r = np.random.default_rng(seed); out = set()
    while len(out) < n:
        out.add(f"{r.choice(prenoms)} {r.choice(noms)} {r.integers(1,99):02d}")
    return sorted(out)
employes = noms_uniques(300, 11); approbateurs = noms_uniques(40, 12)
niveau_appr = {a: int(rng.choice([1,2,3], p=[0.4,0.35,0.25])) for a in approbateurs}
depts = ["Finance","Ressources humaines","Logistique","Commercial","Informatique","Production"]
budget = {d: float(round(rng.uniform(5e6, 5e7), -3)) for d in depts}
emp_dept = {e: rng.choice(depts) for e in employes}
dates = pd.bdate_range("2024-01-01", "2024-05-31")
d_start = rng.choice(dates, N); emp = rng.choice(employes, N); appr = rng.choice(approbateurs, N)
montant = np.round(rng.lognormal(6.3, 0.95, N), 2)
lam = 0.7 + 0.6*(montant > 1000) + 1.7*(montant > 2000)
boucles = np.minimum(1 + rng.poisson(lam), 9)
dow = pd.DatetimeIndex(d_start).dayofweek
base_logn = rng.lognormal(0.9, 0.55, N)          # composante aléatoire de base
fri_draw = rng.uniform(1.5, 4.0, N)              # tirage de l'effet vendredi
heavy_draw = rng.uniform(1.5, 5.0, N)            # tirage de l'effet de surcharge
is_fri = (dow == 4)
lvl1 = np.array([niveau_appr[a] == 1 for a in appr])

def duree(f_mult=1.0, cap=9, h_mult=1.0):
    b = np.minimum(boucles, cap)
    d = base_logn + 1.0*b
    d = d + f_mult * np.where(is_fri, fri_draw, 0.0)
    d = d + h_mult * np.where(lvl1 & (b >= 5), heavy_draw, 0.0)
    return np.round(d, 2)

# ---- validation du rejeu : la durée de référence doit égaler celle de l'entrepôt ----
fa = pd.read_csv(os.path.join(BASE, "entrepot", "FaitApprobation.csv"))
ids = fa["id_instance"].to_numpy() - 1                      # instances retenues par l'ETL (9 825)
ref = duree()
ecart_max = float(np.abs(ref[ids] - fa["duree_jours"].to_numpy()).max())
assert ecart_max < 1e-9, f"rejeu non conforme (écart max {ecart_max})"
assert (boucles[ids] == fa["nb_boucles"].to_numpy()).all()

scen = [
 ("0. Référence (situation actuelle)",            dict()),
 ("1. Vendredi : report réduit de 50 %",          dict(f_mult=.5)),
 ("2. Vendredi : plus aucun report",              dict(f_mult=0.)),
 ("3. Plafond de 5 boucles",                      dict(cap=5)),
 ("4. Plafond de 4 boucles",                      dict(cap=4)),
 ("5. Surcharge niveau 1 réduite de 50 %",        dict(h_mult=.5)),
 ("6. Surcharge niveau 1 supprimée",              dict(h_mult=0.)),
 ("7. Combinaison modérée (1 + 3 + 5)",           dict(f_mult=.5, cap=5, h_mult=.5)),
 ("8. Combinaison ambitieuse (2 + 4 + 6)",        dict(f_mult=0., cap=4, h_mult=0.)),
]
rb = np.random.default_rng(7)
boot_idx = [rb.integers(0, len(ids), len(ids)) for _ in range(2000)]
rows = []
for nom, kw in scen:
    d = duree(**kw)[ids]
    lent = (d > SEUIL).astype(int)
    boots = np.array([lent[i].mean() for i in boot_idx])
    rows.append({"scenario": nom, "taux_lent_pct": round(100*lent.mean(), 1),
        "ic95_bas": round(100*np.quantile(boots, .025), 1), "ic95_haut": round(100*np.quantile(boots, .975), 1),
        "objectif_diligent_pct": round(100*(1 - lent.mean()), 1), "atteint_90": bool(1 - lent.mean() >= .9),
        "duree_moy": round(float(d.mean()), 2), "p90": round(float(np.quantile(d, .9)), 2), "p99": round(float(np.quantile(d, .99)), 2),
        "instances_lentes": int(lent.sum())})
res = pd.DataFrame(rows)
base_lent = res.loc[0, "taux_lent_pct"]; base_moy = res.loc[0, "duree_moy"]
res["gain_points"] = (base_lent - res["taux_lent_pct"]).round(1)
res["gain_duree_moy_j"] = (base_moy - res["duree_moy"]).round(2)

# dossiers concernés par chaque mesure (périmètre)
perim = {"dossiers_deposes_vendredi": int(is_fri[ids].sum()),
         "dossiers_plus_de_4_boucles": int((boucles[ids] > 4).sum()), "dossiers_plus_de_5_boucles": int((boucles[ids] > 5).sum()),
         "dossiers_surcharge_niveau1_5boucles_et_plus": int((lvl1[ids] & (boucles[ids] >= 5)).sum()),
         "n_instances": int(len(ids)), "ecart_max_rejeu": ecart_max}
# plus petit ensemble de mesures « ambitieuses » atteignant l'objectif (parmi les 7 combinaisons non vides)
import itertools
combos = []
for f, c, h in itertools.product([1., 0.], [9, 4], [1., 0.]):
    if (f, c, h) == (1., 9, 1.): continue
    lent = (duree(f, c, h)[ids] > SEUIL).mean()
    combos.append({"vendredi_supprime": f == 0., "plafond_4": c == 4, "surcharge_supprimee": h == 0.,
                   "nb_mesures": int((f == 0.) + (c == 4) + (h == 0.)), "taux_lent_pct": round(100*lent, 1), "atteint_90": bool(1-lent >= .9)})
res.to_csv(os.path.join(BASE, "scenarios_optimisation.csv"), index=False, encoding="utf-8")
json.dump({"scenarios": rows, "perimetre": perim, "combinaisons_mesures_ambitieuses": combos},
          open(os.path.join(BASE, "scenarios_resultats.json"), "w"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(res.drop(columns=["instances_lentes"]).to_string(index=False))
print(json.dumps(perim, ensure_ascii=False))
print(pd.DataFrame(combos).to_string(index=False))

# ---------------------------------------------------------------- VISUALISATIONS (matplotlib)
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10})
C1, C2, C3, C4 = "#2a6f97", "#e76f51", "#2a9d8f", "#8d99ae"
def sauver(fig, nom):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, nom), bbox_inches="tight"); plt.close(fig)
labels = [s.split(". ", 1)[1] if ". " in s else s for s in res["scenario"]]
n_sc = len(res); y = np.arange(n_sc)[::-1]
couleurs = [C4] + [C1]*6 + [C3]*2

# 1) Taux d'approbations lentes par scénario (IC 95 % bootstrap) et objectif de 90 % de dossiers diligents
fig, ax = plt.subplots(figsize=(10, 5.5))
err = [res["taux_lent_pct"] - res["ic95_bas"], res["ic95_haut"] - res["taux_lent_pct"]]
ax.barh(y, res["taux_lent_pct"], xerr=err, color=couleurs, capsize=3)
ax.axvline(10, color=C2, ls="--", lw=2, label="Objectif : ≤ 10 % de lents (90 % diligents)")
for yi, v in zip(y, res["taux_lent_pct"]): ax.text(v+.8, yi, f"{v:.1f} %", va="center", fontsize=9)
ax.set_yticks(y, labels); ax.set_xlabel("Taux d'approbations lentes (%)  — barres : IC 95 % bootstrap")
ax.set_title("Scénarios d'optimisation : effet sur le taux d'approbations lentes (> 8 j)"); ax.legend(loc="lower right")
sauver(fig, "scen_01_taux_lent.png")

# 2) Gain en points de taux lent et en jours moyens
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
axs[0].barh(y, res["gain_points"], color=couleurs); axs[0].set_xlabel("Gain (points de %)"); axs[0].set_title("Réduction du taux lent vs référence")
axs[1].barh(y, res["gain_duree_moy_j"], color=couleurs); axs[1].set_xlabel("Gain (jours)"); axs[1].set_title("Réduction de la durée moyenne")
axs[0].set_yticks(y, labels)
for ax_, col in zip(axs, ["gain_points", "gain_duree_moy_j"]):
    for yi, v in zip(y, res[col]): ax_.text(v, yi, f" {v:.1f}" if col == "gain_points" else f" {v:.2f}", va="center", fontsize=9)
sauver(fig, "scen_02_gains.png")

# 3) Distribution des durées : référence vs combinaisons
fig, ax = plt.subplots(figsize=(10, 5))
bins = np.linspace(0, 30, 80)
for kw, nom, col in [(dict(), "Référence", C4), (dict(f_mult=.5, cap=5, h_mult=.5), "Combinaison modérée", C1),
                     (dict(f_mult=0., cap=4, h_mult=0.), "Combinaison ambitieuse", C3)]:
    ax.hist(duree(**kw)[ids], bins=bins, alpha=.55, color=col, label=nom)
ax.axvline(SEUIL, color=C2, ls="--", lw=2, label=f"Seuil lent = {SEUIL:g} j")
ax.set_xlabel("Durée d'approbation (jours)"); ax.set_ylabel("Instances"); ax.set_title("Déplacement de la distribution des durées"); ax.legend()
sauver(fig, "scen_03_distributions.png")

# 4) Moyenne, P90 et P99 par scénario
fig, ax = plt.subplots(figsize=(11, 5)); xx = np.arange(n_sc); w = .27
ax.bar(xx-w, res["duree_moy"], w, color=C3, label="Moyenne"); ax.bar(xx, res["p90"], w, color=C1, label="P90"); ax.bar(xx+w, res["p99"], w, color=C2, label="P99")
ax.axhline(SEUIL, color="k", ls=":", label=f"Seuil {SEUIL:g} j")
ax.set_xticks(xx, [f"S{i}" for i in range(n_sc)]); ax.set_ylabel("Jours"); ax.set_title("Durée moyenne, P90 et P99 par scénario (S0 = référence)")
ax.legend(ncol=4)
sauver(fig, "scen_04_percentiles.png")

# 5) Combinaisons de mesures ambitieuses : quelles mesures suffisent à atteindre l'objectif ?
cb = pd.DataFrame(combos).sort_values("taux_lent_pct", ascending=False).reset_index(drop=True)
noms_cb = [" + ".join([n for n, f in [("Vendredi", r.vendredi_supprime), ("Plafond 4", r.plafond_4), ("Surcharge", r.surcharge_supprimee)] if f]) for r in cb.itertuples()]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(noms_cb[::-1], cb["taux_lent_pct"][::-1], color=[C3 if a else C1 for a in cb["atteint_90"][::-1]])
ax.axvline(10, color=C2, ls="--", lw=2, label="Objectif ≤ 10 % de lents")
for i, v in enumerate(cb["taux_lent_pct"][::-1]): ax.text(v+.3, i, f"{v:.1f} %", va="center", fontsize=9)
ax.set_xlabel("Taux d'approbations lentes (%)"); ax.set_title("Combinaisons de mesures (vert = objectif atteint)"); ax.legend()
sauver(fig, "scen_05_combinaisons.png")

# 6) Périmètre des mesures (dossiers concernés)
fig, ax = plt.subplots(figsize=(9, 4.5))
pk = {"Déposés le vendredi": perim["dossiers_deposes_vendredi"], "> 4 boucles": perim["dossiers_plus_de_4_boucles"],
      "> 5 boucles": perim["dossiers_plus_de_5_boucles"], "Surcharge niveau 1\n(≥ 5 boucles)": perim["dossiers_surcharge_niveau1_5boucles_et_plus"]}
b = ax.bar(list(pk.keys()), list(pk.values()), color=C1)
for r, v in zip(b, pk.values()): ax.text(r.get_x()+r.get_width()/2, v, f"{v}\n({100*v/perim['n_instances']:.1f} %)", ha="center", va="bottom")
ax.set_ylim(0, max(pk.values())*1.2); ax.set_ylabel("Dossiers"); ax.set_title(f"Périmètre de chaque mesure (sur {perim['n_instances']} dossiers)")
sauver(fig, "scen_06_perimetre.png")
print(f"Graphiques enregistrés dans : {FIG}")
