"""
Prototype de l'entrepôt de processus sécurisé (mémoire, chapitres 4 et 5).
Cas d'application : processus d'approbation de notes de frais (données SIMULÉES).

Étapes : 1) génération de la source  2) ETL (équivalent des étapes Power Query)
         3) pseudonymisation + chiffrement  4) stockage SQLite (schéma en étoile)
         5) analyse (indicateurs, arbre de décision)  6) vérifications de sécurité
Toutes les valeurs reportées au chapitre 5 sont produites par ce script (graine fixe).
"""
import os, json, time, sqlite3, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")                      # rendu dans des fichiers PNG (pas besoin d'écran)
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from cryptography.fernet import Fernet, InvalidToken
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
COFFRE = os.path.join(BASE, "coffre")        # clé + table de correspondance (hors entrepôt)
ENTREPOT = os.path.join(BASE, "entrepot")    # entrepôt sécurisé + exports pour Power BI
os.makedirs(COFFRE, exist_ok=True); os.makedirs(ENTREPOT, exist_ok=True)
SEED = 2024
rng = np.random.default_rng(SEED)
N = 10000
SEUIL_LENT = 8.0        # jours : comportement « approbation lente » (cf. Grigori et al.)
SEUIL_RISQUE = 2000.0   # u.m. : comportement « risque financier »
res = {}

# ------------------------------------------------------------------ 1. SOURCE
prenoms = ["Awa","Moussa","Fatou","Ibrahima","Aminata","Cheikh","Khady","Ousmane","Mariama","Abdou",
           "Sokhna","Mamadou","Ndeye","Modou","Astou","Babacar","Coumba","Alioune","Rokhaya","Samba"]
noms = ["Diop","Ndiaw","Fall","Sow","Ba","Gueye","Sarr","Diallo","Mbaye","Cisse","Faye","Ndoye","Kane","Sy","Thiam"]
def noms_uniques(n, prefix_seed):
    r = np.random.default_rng(prefix_seed); out = set()
    while len(out) < n:
        out.add(f"{r.choice(prenoms)} {r.choice(noms)} {r.integers(1,99):02d}")
    return sorted(out)
employes = noms_uniques(300, 11)
approbateurs = noms_uniques(40, 12)
niveau_appr = {a: int(rng.choice([1,2,3], p=[0.4,0.35,0.25])) for a in approbateurs}
depts = ["Finance","Ressources humaines","Logistique","Commercial","Informatique","Production"]
budget = {d: float(round(rng.uniform(5e6, 5e7), -3)) for d in depts}
emp_dept = {e: rng.choice(depts) for e in employes}

dates = pd.bdate_range("2024-01-01", "2024-05-31")
d_start = rng.choice(dates, N)
emp = rng.choice(employes, N)
appr = rng.choice(approbateurs, N)
montant = np.round(rng.lognormal(6.3, 0.95, N), 2)
lam = 0.7 + 0.6*(montant > 1000) + 1.7*(montant > 2000)
boucles = np.minimum(1 + rng.poisson(lam), 9)
dow = pd.DatetimeIndex(d_start).dayofweek          # 0 = lundi ... 4 = vendredi
duree = rng.lognormal(0.9, 0.55, N) + 1.0*boucles
duree += np.where(dow == 4, rng.uniform(1.5, 4.0, N), 0.0)                     # effet vendredi
lourd = np.array([niveau_appr[a] == 1 for a in appr]) & (boucles >= 5)
duree += np.where(lourd, rng.uniform(1.5, 5.0, N), 0.0)                        # groupe d'approbateurs surchargé
duree = np.round(duree, 2)
src = pd.DataFrame({
    "id_instance": np.arange(1, N+1), "date_debut": pd.to_datetime(d_start).strftime("%Y-%m-%d"),
    "nom_employe": emp, "departement": [emp_dept[e] for e in emp], "nom_approbateur": appr,
    "niveau_approbateur": [niveau_appr[a] for a in appr], "montant": montant,
    "nb_boucles": boucles, "duree_jours": duree, "budget_annuel": [budget[emp_dept[e]] for e in emp]})
# bruit volontaire pour l'étape de nettoyage
bruit = src.copy()
idx_na = rng.choice(N, 150, replace=False); bruit.loc[idx_na, "montant"] = np.nan
idx_fmt = rng.choice(N, 120, replace=False)
bruit.loc[idx_fmt, "date_debut"] = pd.to_datetime(bruit.loc[idx_fmt, "date_debut"]).dt.strftime("%d/%m/%Y")
idx_dup = rng.choice(N, 80, replace=False); bruit = pd.concat([bruit, bruit.loc[idx_dup]], ignore_index=True)
idx_out = rng.choice(N, 25, replace=False); bruit.loc[idx_out, "duree_jours"] = -1.0
src_path = os.path.join(BASE, "source_brute_SIMULEE.csv"); bruit.to_csv(src_path, index=False)
res["source"] = {"lignes_brutes": len(bruit), "manquants_montant": int(bruit["montant"].isna().sum()),
                 "doublons_injectes": 80, "dates_format_incorrect": 120, "durees_aberrantes": 25}

# ------------------------------------------------------------------ 2. ETL (équivalent Power Query)
t0 = time.perf_counter()
df = pd.read_csv(src_path)
n0 = len(df)
df = df.drop_duplicates(); res["etl_doublons_supprimes"] = n0 - len(df)
def parse_date(s):
    return pd.to_datetime(s, format="%Y-%m-%d") if "-" in s else pd.to_datetime(s, format="%d/%m/%Y")
df["date_debut"] = df["date_debut"].map(parse_date)
n1 = len(df); df = df[df["duree_jours"] > 0]; res["etl_durees_aberrantes_supprimees"] = n1 - len(df)
n2 = len(df); df = df.dropna(subset=["montant"]); res["etl_montants_manquants_supprimes"] = n2 - len(df)
df = df.reset_index(drop=True)
df["jour_semaine"] = df["date_debut"].dt.dayofweek; df["mois"] = df["date_debut"].dt.month
df["tranche_montant"] = pd.cut(df["montant"], [0, 500, 1000, 2000, np.inf], labels=[1,2,3,4]).astype(int)
df["lent"] = (df["duree_jours"] > SEUIL_LENT).astype(int)
df["risque_financier"] = (df["montant"] > SEUIL_RISQUE).astype(int)
df["taxonomie"] = pd.cut(df["duree_jours"], [0,5,10,15,np.inf], labels=["rapide","acceptable","lente","très lente"])
res["lignes_apres_etl"] = len(df)
t_etl = time.perf_counter() - t0

# ------------------------------------------------------------------ 3. PSEUDONYMISATION + CHIFFREMENT
t0 = time.perf_counter()
cle = Fernet.generate_key(); f = Fernet(cle)
open(os.path.join(COFFRE, "cle_fernet.key"), "wb").write(cle)
rng_p = np.random.default_rng(SEED + 1)     # flux distinct : ne perturbe pas la génération des données
noms_e = sorted(df["nom_employe"].unique()); noms_a = sorted(df["nom_approbateur"].unique())
perm_e = rng_p.permutation(len(noms_e)); perm_a = rng_p.permutation(len(noms_a))
map_emp = {n: f"EMP-{perm_e[i]+1:04d}" for i, n in enumerate(noms_e)}    # attribution aléatoire (pas d'ordre alphabétique)
map_app = {n: f"APP-{perm_a[i]+1:03d}" for i, n in enumerate(noms_a)}
pd.DataFrame(list(map_emp.items()), columns=["nom","pseudonyme"]).to_csv(os.path.join(COFFRE, "correspondance_employes.csv"), index=False)
pd.DataFrame(list(map_app.items()), columns=["nom","pseudonyme"]).to_csv(os.path.join(COFFRE, "correspondance_approbateurs.csv"), index=False)
enc = lambda x: f.encrypt(str(x).encode()).decode()
sec = df.copy()
sec["id_employe"] = sec["nom_employe"].map(map_emp); sec["id_approbateur"] = sec["nom_approbateur"].map(map_app)
sec["montant_chiffre"] = sec["montant"].map(enc); sec["budget_annuel_chiffre"] = sec["budget_annuel"].map(enc)
t_secu = time.perf_counter() - t0

# ------------------------------------------------------------------ 4. STOCKAGE SQLite (étoile)
def build_db(path, secured):
    if os.path.exists(path): os.remove(path)
    con = sqlite3.connect(path); cur = con.cursor()
    d = sec if secured else df
    emp_col = "id_employe" if secured else "nom_employe"; app_col = "id_approbateur" if secured else "nom_approbateur"
    mont_col = "montant_chiffre" if secured else "montant"; bud_col = "budget_annuel_chiffre" if secured else "budget_annuel"
    cur.execute(f"CREATE TABLE DimEmploye (id_employe TEXT PRIMARY KEY, departement TEXT)")
    cur.execute(f"CREATE TABLE DimApprobateur (id_approbateur TEXT PRIMARY KEY, niveau_hierarchique INTEGER)")
    cur.execute("CREATE TABLE DimTemps (id_temps TEXT PRIMARY KEY, jour_semaine INTEGER, mois INTEGER, annee INTEGER)")
    cur.execute("CREATE TABLE DimDepartement (nom_departement TEXT PRIMARY KEY, budget_annuel TEXT)")
    cur.execute("""CREATE TABLE FaitApprobation (id_instance INTEGER PRIMARY KEY, id_employe TEXT, id_approbateur TEXT,
        id_temps TEXT, departement TEXT, montant TEXT, tranche_montant INTEGER, duree_jours REAL, nb_boucles INTEGER,
        lent INTEGER, risque_financier INTEGER)""")
    e = d[[emp_col, "departement"]].drop_duplicates(emp_col); e.columns = ["id_employe","departement"]
    a = d[[app_col, "niveau_approbateur"]].drop_duplicates(app_col); a.columns = ["id_approbateur","niveau_hierarchique"]
    t = d.assign(id_temps=d["date_debut"].dt.strftime("%Y-%m-%d"), annee=d["date_debut"].dt.year)[["id_temps","jour_semaine","mois","annee"]].drop_duplicates("id_temps")
    dd = d[["departement", bud_col]].drop_duplicates("departement"); dd.columns = ["nom_departement","budget_annuel"]
    fa = pd.DataFrame({"id_instance": d["id_instance"], "id_employe": d[emp_col], "id_approbateur": d[app_col],
        "id_temps": d["date_debut"].dt.strftime("%Y-%m-%d"), "departement": d["departement"], "montant": d[mont_col].astype(str),
        "tranche_montant": d["tranche_montant"], "duree_jours": d["duree_jours"], "nb_boucles": d["nb_boucles"],
        "lent": d["lent"], "risque_financier": d["risque_financier"]})
    for name, x in [("DimEmploye", e), ("DimApprobateur", a), ("DimTemps", t), ("DimDepartement", dd), ("FaitApprobation", fa)]:
        x.to_sql(name, con, if_exists="append", index=False)
    con.commit(); con.close()
    return {"DimEmploye": e, "DimApprobateur": a, "DimTemps": t, "DimDepartement": dd, "FaitApprobation": fa}
t0 = time.perf_counter(); tables_clair = build_db(os.path.join(BASE, "_entrepot_clair_temoin.db"), False); t_load_clair = time.perf_counter() - t0
t0 = time.perf_counter(); tables = build_db(os.path.join(ENTREPOT, "entrepot_securise.db"), True); t_load_secu = time.perf_counter() - t0
sz_clair = os.path.getsize(os.path.join(BASE, "_entrepot_clair_temoin.db")); sz_secu = os.path.getsize(os.path.join(ENTREPOT, "entrepot_securise.db"))
for k, v in tables.items(): v.to_csv(os.path.join(ENTREPOT, f"{k}.csv"), index=False)      # exports pour Power BI

# mesure isolée du surcoût du chiffrement
vals = df["montant"].tolist()[:len(df)]
t0 = time.perf_counter(); toks = [f.encrypt(str(x).encode()) for x in vals]; t_enc = time.perf_counter() - t0
t0 = time.perf_counter(); _ = [f.decrypt(x) for x in toks]; t_dec = time.perf_counter() - t0
res["surcout"] = {"n_valeurs": len(vals), "chiffrement_s": round(t_enc, 3), "dechiffrement_s": round(t_dec, 3),
    "etl_s": round(t_etl, 3), "pseudo_et_chiffrement_s": round(t_secu, 3), "chargement_clair_s": round(t_load_clair, 3),
    "chargement_securise_s": round(t_load_secu, 3), "taille_clair_ko": round(sz_clair/1024, 1), "taille_securise_ko": round(sz_secu/1024, 1),
    "taille_token_octets": len(toks[0]), "taille_montant_clair_octets": 8}
res["surcout"]["augmentation_taille_pct"] = round(100*(sz_secu - sz_clair)/sz_clair, 1)

# ------------------------------------------------------------------ 5. ANALYSE (indicateurs + arbre)
d = df["duree_jours"]
res["indicateurs"] = {"n": len(df), "moyenne": round(d.mean(), 2), "mediane": round(d.median(), 2),
    "p90": round(d.quantile(.90), 2), "p95": round(d.quantile(.95), 2), "p99": round(d.quantile(.99), 2),
    "ecart_type": round(d.std(), 2), "cv_pct": round(100*d.std()/d.mean(), 1),
    "taux_lent_pct": round(100*df["lent"].mean(), 1), "taux_risque_pct": round(100*df["risque_financier"].mean(), 1),
    "objectif_diligent_pct": round(100*(1 - df["lent"].mean()), 1)}
res["taxonomie"] = {k: int(v) for k, v in df["taxonomie"].value_counts().reindex(["rapide","acceptable","lente","très lente"]).items()}
res["par_departement"] = df.groupby("departement").agg(n=("id_instance","count"), duree_moy=("duree_jours","mean"),
    taux_lent=("lent","mean")).round(3).reset_index().to_dict("records")
res["taux_lent_par_boucles"] = df.groupby("nb_boucles")["lent"].agg(["mean","count"]).round(3).reset_index().to_dict("records")
res["taux_lent_par_jour"] = df.groupby("jour_semaine")["lent"].agg(["mean","count"]).round(3).reset_index().to_dict("records")
res["taux_lent_niveau1_boucles5plus"] = round(float(df[(df.niveau_approbateur==1)&(df.nb_boucles>=5)]["lent"].mean()), 3)
res["taux_lent_autres_boucles5plus"] = round(float(df[(df.niveau_approbateur!=1)&(df.nb_boucles>=5)]["lent"].mean()), 3)

X = pd.DataFrame({"nb_boucles": df["nb_boucles"], "jour_semaine": df["jour_semaine"], "tranche_montant": df["tranche_montant"],
    "niveau_approbateur": df["niveau_approbateur"], "mois": df["mois"]})
X = pd.concat([X, pd.get_dummies(df["departement"], prefix="dept").astype(int)], axis=1)
y = df["lent"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)   # 60 % / 40 % comme Grigori et al.
clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=60, random_state=SEED).fit(Xtr, ytr)
pv = clf.predict(Xva)
base = max(yva.mean(), 1 - yva.mean())
res["arbre"] = {"n_train": len(Xtr), "n_valid": len(Xva), "exactitude": round(accuracy_score(yva, pv), 3),
    "precision_lent": round(precision_score(yva, pv), 3), "rappel_lent": round(recall_score(yva, pv), 3),
    "f1_lent": round(f1_score(yva, pv), 3), "exactitude_reference_majoritaire": round(base, 3),
    "matrice_confusion": confusion_matrix(yva, pv).tolist(),
    "importances": {k: round(float(v), 3) for k, v in sorted(zip(X.columns, clf.feature_importances_), key=lambda z: -z[1]) if v > 0}}
res["regles_arbre"] = export_text(clf, feature_names=list(X.columns))
# lecture des feuilles pour indicateurs de règles
leaves = clf.apply(Xva); rules = []
for leaf in np.unique(leaves):
    m = leaves == leaf; rules.append({"feuille": int(leaf), "n": int(m.sum()), "taux_lent": round(float(yva[m].mean()), 3)})
res["feuilles_valid"] = sorted(rules, key=lambda r: -r["taux_lent"])

# ------------------------------------------------------------------ 6. VÉRIFICATIONS DE SÉCURITÉ
sens_cols = {"nom_employe": set(df["nom_employe"]), "nom_approbateur": set(df["nom_approbateur"])}
montants_txt = set(str(x) for x in df["montant"]); budgets_txt = set(str(x) for x in df["budget_annuel"])
def scan_fichier(path):
    txt = open(path, "rb").read().decode("latin-1")
    n = sum(1 for s in sens_cols["nom_employe"] | sens_cols["nom_approbateur"] if s in txt)
    return n
def scan_db(path):
    con = sqlite3.connect(path); leaks_noms = 0; leaks_val = 0
    for (tname,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for row in con.execute(f"SELECT * FROM {tname}"):
            for cell in row:
                if isinstance(cell, str):
                    if cell in sens_cols["nom_employe"] or cell in sens_cols["nom_approbateur"]: leaks_noms += 1
                    if tname in ("FaitApprobation",) and cell in montants_txt and "gAAAA" not in cell: leaks_val += 1
                    if tname == "DimDepartement" and cell in budgets_txt: leaks_val += 1
    con.close(); return leaks_noms, leaks_val
ln, lv = scan_db(os.path.join(ENTREPOT, "entrepot_securise.db"))
ln_c, lv_c = scan_db(os.path.join(BASE, "_entrepot_clair_temoin.db"))
csv_leaks = {k: scan_fichier(os.path.join(ENTREPOT, f"{k}.csv")) for k in tables}
attributs_sensibles = 4  # nom_employe, nom_approbateur, montant, budget_annuel
attributs_proteges = 4 - (1 if ln > 0 else 0)*2 - (1 if lv > 0 else 0)*2
res["securite"] = {"fuites_noms_entrepot_securise": ln, "fuites_valeurs_entrepot_securise": lv,
    "fuites_noms_entrepot_temoin_clair": ln_c, "fuites_valeurs_entrepot_temoin_clair": lv_c,
    "fuites_noms_exports_powerbi": csv_leaks, "attributs_sensibles": attributs_sensibles,
    "attributs_proteges_effectivement": max(attributs_proteges, 0)}
# k-anonymat sur les quasi-identifiants exposés à la restitution (dimensions jointes à la table de faits)
qi = ["departement", "tranche_montant", "jour_semaine", "niveau_approbateur"]
grp = df.groupby(qi).size()
res["k_anonymat"] = {"quasi_identifiants": qi, "k_min": int(grp.min()), "n_classes": int(len(grp)),
    "part_enregistrements_dans_classes_k_ge_5_pct": round(100*float(grp[grp >= 5].sum())/len(df), 1),
    "part_enregistrements_dans_classes_k_ge_10_pct": round(100*float(grp[grp >= 10].sum())/len(df), 1)}
# contrôle d'accès : rôle analyste (sans clé) vs rôle habilité (avec clé)
con = sqlite3.connect(os.path.join(ENTREPOT, "entrepot_securise.db"))
tok = con.execute("SELECT montant FROM FaitApprobation WHERE id_instance = 1").fetchone()[0]
row_true = float(df.loc[df["id_instance"] == 1, "montant"].iloc[0])
def lire_montant(token, cle_utilisee):
    try: return float(Fernet(cle_utilisee).decrypt(token.encode()).decode())
    except (InvalidToken, ValueError, TypeError): return None
acces = {"analyste_sans_cle": "aucune clé fournie -> lecture impossible (jeton opaque)",
         "cle_erronee_refusee": lire_montant(tok, Fernet.generate_key()) is None,
         "role_habilite_dechiffre_correctement": lire_montant(tok, cle) == row_true}
# intégrité : altération d'un jeton détectée
alt = tok[:-4] + ("AAAA" if not tok.endswith("AAAA") else "BBBB")
acces["alteration_detectee"] = lire_montant(alt, cle) is None
res["controle_acces"] = acces
# schéma exposé à Power BI : colonnes des exports
res["colonnes_exports"] = {k: list(v.columns) for k, v in tables.items()}
# réversibilité de la pseudonymisation uniquement via le coffre
res["pseudonymisation_reversible_via_coffre"] = bool(pd.read_csv(os.path.join(COFFRE, "correspondance_employes.csv")).shape[0] == df["nom_employe"].nunique())
con.close()
os.remove(os.path.join(BASE, "_entrepot_clair_temoin.db"))

# ------------------------------------------------------------------ 7. VISUALISATIONS (matplotlib)
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10})
C1, C2, C3, C4 = "#2a6f97", "#e76f51", "#2a9d8f", "#8d99ae"
JOURS = ["Lun", "Mar", "Mer", "Jeu", "Ven"]
def sauver(fig, nom):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, nom), bbox_inches="tight"); plt.close(fig)

# 7.1 ETL : volumétrie à chaque étape de nettoyage
fig, ax = plt.subplots(figsize=(9, 4.5))
etapes = ["Source brute", "Doublons\nsupprimés", "Durées aberrantes\nsupprimées", "Montants manquants\nsupprimés"]
vals = [res["source"]["lignes_brutes"],
        res["source"]["lignes_brutes"] - res["etl_doublons_supprimes"],
        res["source"]["lignes_brutes"] - res["etl_doublons_supprimes"] - res["etl_durees_aberrantes_supprimees"],
        res["lignes_apres_etl"]]
b = ax.bar(etapes, vals, color=[C4, C1, C1, C3])
for r, v in zip(b, vals): ax.text(r.get_x()+r.get_width()/2, v+30, f"{v:,}".replace(",", " "), ha="center", fontweight="bold")
ax.set_ylim(min(vals)*0.97, max(vals)*1.015); ax.set_ylabel("Nombre d'instances")
ax.set_title("ETL : instances conservées à chaque étape de nettoyage")
sauver(fig, "01_etl_nettoyage.png")

# 7.2 Distribution des durées + seuil + percentiles
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.hist(df["duree_jours"], bins=60, color=C1, alpha=.85)
ax.axvline(SEUIL_LENT, color=C2, ls="--", lw=2, label=f"Seuil « lent » = {SEUIL_LENT:g} j")
for q, c in [("mediane", C3), ("p90", "k"), ("p99", C4)]:
    ax.axvline(res["indicateurs"][q], color=c, ls=":", lw=1.5, label=f"{q} = {res['indicateurs'][q]} j")
ax.set_xlabel("Durée d'approbation (jours)"); ax.set_ylabel("Instances")
ax.set_title(f"Distribution des durées (taux lent = {res['indicateurs']['taux_lent_pct']} %)"); ax.legend()
sauver(fig, "02_distribution_durees.png")

# 7.3 Taxonomie des comportements
fig, ax = plt.subplots(figsize=(7, 4.5))
tx = res["taxonomie"]; b = ax.bar(list(tx.keys()), list(tx.values()), color=[C3, C1, "#e9c46a", C2])
for r, v in zip(b, tx.values()): ax.text(r.get_x()+r.get_width()/2, v, f"{v}\n({100*v/len(df):.1f} %)", ha="center", va="bottom")
ax.set_ylim(0, max(tx.values())*1.18); ax.set_ylabel("Instances"); ax.set_title("Taxonomie des durées d'approbation")
sauver(fig, "03_taxonomie.png")

# 7.4 Facteurs de lenteur : boucles, jour de la semaine, durée par département
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
g = df.groupby("nb_boucles")["lent"].mean()*100
axs[0].bar(g.index, g.values, color=C1); axs[0].set_xlabel("Nombre de boucles"); axs[0].set_ylabel("Taux d'approbations lentes (%)")
axs[0].set_title("Lenteur selon les boucles de retour")
g = df.groupby("jour_semaine")["lent"].mean()*100
axs[1].bar([JOURS[i] for i in g.index], g.values, color=[C2 if i == 4 else C1 for i in g.index])
axs[1].set_title("Lenteur selon le jour de dépôt (effet vendredi)"); axs[1].set_ylabel("Taux lent (%)")
g = df.groupby("departement")["duree_jours"].mean().sort_values()
axs[2].barh(g.index, g.values, color=C3); axs[2].set_xlabel("Durée moyenne (jours)"); axs[2].set_title("Durée moyenne par département")
sauver(fig, "04_facteurs_lenteur.png")

# 7.5 Surcharge des approbateurs de niveau 1 (boucles >= 5) vs autres
fig, ax = plt.subplots(figsize=(6, 4.5))
v = [100*res["taux_lent_niveau1_boucles5plus"], 100*res["taux_lent_autres_boucles5plus"]]
b = ax.bar(["Niveau 1\n(≥ 5 boucles)", "Niveaux 2-3\n(≥ 5 boucles)"], v, color=[C2, C1])
for r, x in zip(b, v): ax.text(r.get_x()+r.get_width()/2, x+.5, f"{x:.1f} %", ha="center", fontweight="bold")
ax.set_ylabel("Taux d'approbations lentes (%)"); ax.set_title("Groupe d'approbateurs surchargé"); ax.set_ylim(0, max(v)*1.15)
sauver(fig, "05_surcharge_niveau1.png")

# 7.6 Arbre de décision
fig, ax = plt.subplots(figsize=(20, 9))
plot_tree(clf, feature_names=list(X.columns), class_names=["non lent", "lent"], filled=True, rounded=True, fontsize=8, ax=ax, impurity=False)
ax.set_title("Arbre de décision (prédiction des approbations lentes)")
sauver(fig, "06_arbre_decision.png")

# 7.7 Évaluation de l'arbre : matrice de confusion + importances
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
cm = np.array(res["arbre"]["matrice_confusion"]); axs[0].imshow(cm, cmap="Blues"); axs[0].grid(False)
for (i, j), x in np.ndenumerate(cm): axs[0].text(j, i, x, ha="center", va="center", fontsize=14, color="white" if x > cm.max()/2 else "black")
axs[0].set_xticks([0, 1], ["non lent", "lent"]); axs[0].set_yticks([0, 1], ["non lent", "lent"])
axs[0].set_xlabel("Prédit"); axs[0].set_ylabel("Réel")
axs[0].set_title(f"Matrice de confusion (exactitude {res['arbre']['exactitude']}, rappel {res['arbre']['rappel_lent']})")
imp = res["arbre"]["importances"]; axs[1].barh(list(imp.keys())[::-1], list(imp.values())[::-1], color=C3)
axs[1].set_xlabel("Importance"); axs[1].set_title("Importance des variables")
sauver(fig, "07_evaluation_arbre.png")

# 7.8 Sécurité : fuites en clair vs entrepôt sécurisé + k-anonymat
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
sc = res["securite"]; x = np.arange(2); w = .38
axs[0].bar(x-w/2, [sc["fuites_noms_entrepot_temoin_clair"], sc["fuites_valeurs_entrepot_temoin_clair"]], w, color=C2, label="Entrepôt en clair (témoin)")
axs[0].bar(x+w/2, [sc["fuites_noms_entrepot_securise"], sc["fuites_valeurs_entrepot_securise"]], w, color=C3, label="Entrepôt sécurisé")
axs[0].set_xticks(x, ["Noms en clair", "Valeurs sensibles\n(montants, budgets)"]); axs[0].set_ylabel("Cellules exposées")
axs[0].set_title("Fuites détectées par balayage de la base"); axs[0].legend()
tailles = grp.values; axs[1].hist(tailles, bins=40, color=C1)
axs[1].axvline(5, color=C2, ls="--", label="k = 5"); axs[1].axvline(tailles.min(), color="k", ls=":", label=f"k min = {tailles.min()}")
axs[1].set_xlabel("Taille de la classe d'équivalence"); axs[1].set_ylabel("Nombre de classes")
axs[1].set_title(f"k-anonymat ({res['k_anonymat']['part_enregistrements_dans_classes_k_ge_5_pct']} % des enregistrements avec k ≥ 5)"); axs[1].legend()
sauver(fig, "08_securite.png")

# 7.9 Surcoût de la sécurisation
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3)); s = res["surcout"]
axs[0].bar(["Chargement\nen clair", "Chargement\nsécurisé"], [s["chargement_clair_s"], s["chargement_securise_s"]], color=[C4, C3])
axs[0].set_ylabel("Secondes"); axs[0].set_title("Temps de chargement SQLite")
axs[1].bar(["Chiffrement", "Déchiffrement"], [s["chiffrement_s"], s["dechiffrement_s"]], color=[C1, C2])
axs[1].set_ylabel("Secondes"); axs[1].set_title(f"Fernet sur {s['n_valeurs']} montants")
axs[2].bar(["Entrepôt\nen clair", "Entrepôt\nsécurisé"], [s["taille_clair_ko"], s["taille_securise_ko"]], color=[C4, C3])
axs[2].set_ylabel("Ko"); axs[2].set_title(f"Taille de la base (+{s['augmentation_taille_pct']} %)")
sauver(fig, "09_surcout_securite.png")
print(f"Graphiques enregistrés dans : {FIG}")

json.dump(res, open(os.path.join(BASE, "resultats.json"), "w"), ensure_ascii=False, indent=2, default=str)
df.to_pickle(os.path.join(BASE, "df_clair.pkl"))
print(json.dumps({k: v for k, v in res.items() if k not in ("regles_arbre",)}, ensure_ascii=False, indent=1, default=str)[:6000])
print(res["regles_arbre"])
