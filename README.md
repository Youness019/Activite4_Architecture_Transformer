# Activité Pratique N°4 — Architecture Transformer

**Module :** IA Générative Multi Modale (5 IADADA — EMSI)  
**Encadrant :** Pr. Mohamed YOUSSFI  
**Étudiant :** Youness Mezzaoui

## Contenu du notebook `activite4_architecture_transformer.ipynb`
### Première Partie : Séries temporelles et Modèles Pré-entraînés
1. Génération d'une série temporelle `y = sin(x)` (fenêtre de 10 éléments).
2. Création, entraînement et comparaison de **RNN**, **LSTM** et **Transformer** sur la prédiction de la valeur suivante.
3. Génération de texte avec **GPT-2** (décodeur autorégressif).
4. Prédiction d'un mot masqué `[MASK]` avec **BERT** (encodeur bidirectionnel).

### Deuxième Partie : Exercices d'implémentation from scratch
* **Exercice 1 — `EnergyTransformer`** : prédiction horaire de `Global_active_power` (fenêtre 24h, `Linear(1,32)`, 2 couches `TransformerEncoderLayer`, comparaison MAE/RMSE en kW vs Persistance et Référence 24h, graphique sur 7 jours + réponses aux 5 questions).
* **Exercice 2 — `MiniGPT`** : Transformer autorégressif caractère par caractère sur `corpus.txt` (masque causal `torch.triu`, 2 blocs 4 têtes dim 64, test de causalité en `eval()`, génération de 200 caractères aux températures `0.5`, `1.0`, `1.5` + réponses aux 3 questions).
* **Exercice 3 — `MiniBERT`** : Transformer bidirectionnel par mots (`PAD=0, UNK=1, CLS=2, SEP=3, MASK=4`, masquage 15% selon 80/10/10, `CrossEntropyLoss(ignore_index=-100)`, test d'invariance au padding, exactitude et top-3 propositions + réponses aux 3 questions).

## Lancement
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook activite4_architecture_transformer.ipynb
```
> Pour l'Exercice 1, décompressez `household_power_consumption.txt` dans le même dossier que le notebook (le notebook inclut aussi un générateur de secours réaliste si le fichier est absent afin de pouvoir tout tester immédiatement).
