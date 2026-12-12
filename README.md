# Mairie Lisible

Tapez le nom de votre ville et voyez, en clair, ce que votre conseil municipal a décidé, quand, et avec quel vote. Chaque information renvoie au document officiel d'où elle vient.

Projet open source (licence AGPL-3.0), données sous Licence Ouverte 2.0.

## État actuel : test de faisabilité

Avant de construire le site, on vérifie que la partie la plus risquée fonctionne : lire les comptes rendus PDF du conseil municipal de Cachan et en extraire chaque délibération avec son vote, grâce à un petit modèle d'IA qui tourne sans carte graphique.

| Étape | Script | Ce qu'elle fait |
| --- | --- | --- |
| 1 | `spike/01_download.py` | Télécharge les PDF listés dans `spike/sources.yaml` |
| 2 | `spike/02_extract_text.py` | Extrait le texte, refait l'OCR, compare la qualité |
| 3 | `spike/03_segment.py` | Découpe le texte en délibérations |
| 4 | `spike/04_llm_extract.py` | Fait extraire thème, vote et résumé par l'IA (Qwen3-4B, llama.cpp) |
| 5 | `spike/05_evaluate.py` | Compare aux annotations de `spike/annotations.csv` |

### Lancer le test

Onglet **Actions** → **Test de faisabilité** → **Run workflow**. Les résultats s'affichent dans le résumé de l'exécution et sont téléchargeables (artefact `resultats-test`).
