"""
Renforcement de l'évaluation (remarques I3 et I4 de l'encadrant).
Script SÉPARÉ : il ne modifie ni pipeline.py ni les chiffres déjà cités dans le mémoire.

Prérequis : avoir lancé pipeline.py (il produit df_clair.pkl et resultats.json).

1) k-anonymat : généralisation progressive des quasi-identifiants + suppression résiduelle
   pour atteindre k >= 5, avec mesure de la perte d'utilité (arbre de décision réentraîné).
2) Arbre de décision : validation croisée stratifiée à 5 plis (moyenne, écart-type),
   essai du pondérage des classes, courbe précision-rappel.

Sorties : renforcement_resultats.json et figures/10_k5_utilite.png, figures/11_precision_rappel.png
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, precision_recall_curve, average_precision_score

BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 2024
df = pd.read_pickle(os.path.join(BASE, "df_clair.pkl"))
res_pipe = json.load(open(os.path.join(BASE, "resultats.json")))
res = {}

# ------------------------------------------------------------------ outils communs
def matrice(d, jour_col="jour_semaine", tranche_col="tranche_montant"):
    X = pd.DataFrame({"nb_boucles": d["nb_boucles"], "jour_semaine": d[jour_col], "tranche_montant": d[tranche_col],
                      "niveau_approbateur": d["niveau_approbateur"], "mois": d["mois"]})
    return pd.concat([X, pd.get_dummies(d["departement"], prefix="dept").astype(int)], axis=1)

def arbre(class_weight=None):
    return DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=60,
                                  class_weight=class_weight, random_state=SEED)

def eval_split(d, **kw):
    """Même protocole que pipeline.py : découpage stratifié 60/40, graine 2024."""
    X, y = matrice(d, **kw), d["lent"]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    pv = arbre().fit(Xtr, ytr).predict(Xva)
    return {"exactitude": round(accuracy_score(yva, pv), 3), "precision": round(precision_score(yva, pv, zero_division=0), 3),
            "rappel": round(recall_score(yva, pv), 3), "f1": round(f1_score(yva, pv), 3), "n_valid": int(len(yva))}

# ------------------------------------------------------------------ 1. k-anonymat >= 5
QI = ["departement", "tranche_montant", "jour_semaine", "niveau_approbateur"]
d = df.copy()
d["tranche_g"] = d["tranche_montant"]
d["jour_g"] = d["jour_semaine"]

def mesure(dd, qi):
    g = dd.groupby(qi).size()
    return {"n_classes": int(len(g)), "k_min": int(g.min()),
            "pct_enreg_k_ge_5": round(100 * float(g[g >= 5].sum()) / len(dd), 1),
            "pct_enreg_k_ge_10": round(100 * float(g[g >= 10].sum()) / len(dd), 1),
            "n_enreg_classes_inf_5": int(g[g < 5].sum())}

niveaux = []
qi0 = QI
niveaux.append(("G0 : attributs d'origine", mesure(d, qi0), eval_split(d)))
# G1 : fusion des tranches de montant 3 et 4 (>= 1000 u.m.)
d["tranche_g"] = d["tranche_montant"].replace({4: 3})
qi1 = ["departement", "tranche_g", "jour_semaine", "niveau_approbateur"]
niveaux.append(("G1 : tranches 3 et 4 fusionnées", mesure(d, qi1), eval_split(d, tranche_col="tranche_g")))
# G2 : G1 + regroupement des jours (lundi-mardi, mercredi-jeudi, vendredi isolé pour ne pas détruire le facteur vendredi)
d["jour_g"] = d["jour_semaine"].map({0: 0, 1: 0, 2: 1, 3: 1, 4: 2})
qi2 = ["departement", "tranche_g", "jour_g", "niveau_approbateur"]
niveaux.append(("G2 : G1 + jours regroupés (lun-mar, mer-jeu, ven)", mesure(d, qi2), eval_split(d, jour_col="jour_g", tranche_col="tranche_g")))
# G3 : G2 + suppression des enregistrements restant dans des classes de taille < 5
taille = d.groupby(qi2)["id_instance"].transform("size")
d3 = d[taille >= 5].copy()
niveaux.append(("G3 : G2 + suppression des classes < 5", mesure(d3, qi2), eval_split(d3, jour_col="jour_g", tranche_col="tranche_g")))
res["k_anonymat"] = [{"niveau": n, **m, **{"utilite_" + k: v for k, v in u.items()}} for n, m, u in niveaux]
res["k_anonymat_enreg_supprimes"] = int(len(d) - len(d3))
res["k_anonymat_taux_lent_vendredi_avant_apres"] = {
    "avant_pct": round(100 * float(df[df.jour_semaine == 4]["lent"].mean()), 1),
    "apres_pct": round(100 * float(d3[d3.jour_g == 2]["lent"].mean()), 1)}
print("=== k-anonymat ===")
for n, m, u in niveaux: print(n, m, u)
print("supprimés :", res["k_anonymat_enreg_supprimes"], res["k_anonymat_taux_lent_vendredi_avant_apres"])

# ------------------------------------------------------------------ 2. validation croisée de l'arbre
X, y = matrice(df), df["lent"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"exactitude": "accuracy", "precision": "precision", "rappel": "recall", "f1": "f1"}
def resume(clf):
    s = cross_validate(clf, X, y, cv=cv, scoring=scoring)
    return {k: {"moyenne": round(float(s["test_" + k].mean()), 3), "ecart_type": round(float(s["test_" + k].std(ddof=1)), 3)} for k in scoring}
res["validation_croisee_5_plis"] = {"arbre_standard": resume(arbre()), "arbre_classes_ponderees": resume(arbre("balanced"))}
print("\n=== validation croisée ===")
print(json.dumps(res["validation_croisee_5_plis"], ensure_ascii=False, indent=1))

# courbe précision-rappel (prédictions hors-échantillon, 5 plis)
proba = cross_val_predict(arbre(), X, y, cv=cv, method="predict_proba")[:, 1]
proba_w = cross_val_predict(arbre("balanced"), X, y, cv=cv, method="predict_proba")[:, 1]
p, r, _ = precision_recall_curve(y, proba); pw, rw, _ = precision_recall_curve(y, proba_w)
res["precision_rappel"] = {"average_precision_standard": round(float(average_precision_score(y, proba)), 3),
                           "average_precision_pondere": round(float(average_precision_score(y, proba_w)), 3),
                           "taux_lent_reference": round(float(y.mean()), 3)}
print(res["precision_rappel"])

# ------------------------------------------------------------------ 3. figures
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "font.size": 8, "axes.titlesize": 8.5})
C1, C2, C3, C4 = "#2a6f97", "#e76f51", "#2a9d8f", "#8d99ae"
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
lab = ["G0", "G1", "G2", "G3"]
ax[0].plot(lab, [n[1]["pct_enreg_k_ge_5"] for n in niveaux], marker="o", color=C3)
ax[0].set_ylabel("% d'enregistrements en classes k ≥ 5"); ax[0].set_title("Atteinte de k ≥ 5")
for i, n in enumerate(niveaux): ax[0].annotate(f"k min = {n[1]['k_min']}", (i, n[1]["pct_enreg_k_ge_5"]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7)
ax[0].set_ylim(95, 101)
x = np.arange(4); w = .38
ax[1].bar(x - w/2, [n[2]["precision"] * 100 for n in niveaux], w, color=C1, label="Précision")
ax[1].bar(x + w/2, [n[2]["rappel"] * 100 for n in niveaux], w, color=C2, label="Rappel")
ax[1].set_xticks(x, lab); ax[1].set_ylabel("%"); ax[1].set_title("Utilité de l'arbre après généralisation"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "10_k5_utilite.png"), bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.plot(r, p, color=C1, label=f"Arbre standard (AP = {res['precision_rappel']['average_precision_standard']})")
ax.plot(rw, pw, color=C2, label=f"Classes pondérées (AP = {res['precision_rappel']['average_precision_pondere']})")
ax.axhline(y.mean(), color=C4, ls="--", label=f"Hasard ({y.mean():.3f})")
ax.set_xlabel("Rappel"); ax.set_ylabel("Précision"); ax.set_title("Courbe précision-rappel (5 plis)"); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "11_precision_rappel.png"), bbox_inches="tight"); plt.close(fig)

json.dump(res, open(os.path.join(BASE, "renforcement_resultats.json"), "w"), ensure_ascii=False, indent=2)
print("\nÉcrit : renforcement_resultats.json, figures/10_k5_utilite.png, figures/11_precision_rappel.png")
