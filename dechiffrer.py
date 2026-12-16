"""
Déchiffrement de l'entrepôt sécurisé (rôle HABILITÉ uniquement).

Nécessite l'accès au dossier « coffre/ » (clé Fernet + tables de correspondance).
À lancer APRÈS pipeline.py (la clé et l'entrepôt doivent provenir de la même exécution).

Sorties (dossier « sortie_dechiffree/ ») :
  - FaitApprobation_dechiffre.csv : montants en clair + noms réels
  - DimDepartement_dechiffre.csv  : budgets annuels en clair
"""
import os, sqlite3
import pandas as pd
from cryptography.fernet import Fernet, InvalidToken

BASE = os.path.dirname(os.path.abspath(__file__))
COFFRE = os.path.join(BASE, "coffre")
DB = os.path.join(BASE, "entrepot", "entrepot_securise.db")
SORTIE = os.path.join(BASE, "sortie_dechiffree")
os.makedirs(SORTIE, exist_ok=True)

# 1. Charger la clé existante (ne jamais en générer une nouvelle ici)
chemin_cle = os.path.join(COFFRE, "cle_fernet.key")
if not os.path.exists(chemin_cle):
    raise SystemExit(f"Clé introuvable : {chemin_cle}. Accès refusé (rôle non habilité ?).")
f = Fernet(open(chemin_cle, "rb").read())

echecs = 0
def dechiffrer(token):
    """Déchiffre un jeton Fernet -> float. Renvoie None si clé erronée ou jeton altéré."""
    global echecs
    try:
        return float(f.decrypt(token.encode()).decode())
    except (InvalidToken, ValueError, AttributeError):
        echecs += 1
        return None

# 2. Lire l'entrepôt et déchiffrer les attributs sensibles
con = sqlite3.connect(DB)
faits = pd.read_sql("SELECT * FROM FaitApprobation", con)
dept = pd.read_sql("SELECT * FROM DimDepartement", con)
con.close()

faits["montant"] = faits["montant"].map(dechiffrer)
dept["budget_annuel"] = dept["budget_annuel"].map(dechiffrer)

# 3. Lever la pseudonymisation via les tables de correspondance du coffre
emp = pd.read_csv(os.path.join(COFFRE, "correspondance_employes.csv")).rename(
    columns={"nom": "nom_employe", "pseudonyme": "id_employe"})
app = pd.read_csv(os.path.join(COFFRE, "correspondance_approbateurs.csv")).rename(
    columns={"nom": "nom_approbateur", "pseudonyme": "id_approbateur"})
faits = faits.merge(emp, on="id_employe", how="left").merge(app, on="id_approbateur", how="left")

# 4. Contrôles et export
print(f"Lignes déchiffrées : {len(faits)} | échecs de déchiffrement : {echecs}")
print(f"Montants manquants : {faits['montant'].isna().sum()} | noms non retrouvés : {faits['nom_employe'].isna().sum()}")
print("\nAperçu des faits :")
print(faits[["id_instance", "nom_employe", "nom_approbateur", "montant", "duree_jours", "nb_boucles"]].head())
print("\nBudgets annuels par département :")
print(dept)

faits.to_csv(os.path.join(SORTIE, "FaitApprobation_dechiffre.csv"), index=False)
dept.to_csv(os.path.join(SORTIE, "DimDepartement_dechiffre.csv"), index=False)
print(f"\nExports écrits dans : {SORTIE}")
