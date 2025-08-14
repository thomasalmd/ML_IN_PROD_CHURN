## dbt — Modèles
- **sources.yml** : déclarations des sources RAW (KKBOX_*).
- **features/** : transformations de features (rolling usage 30d, résumé transactions).
- **marts/** : table d'entraînement/serving (join features + label).
- **schema.yml** : tests not_null/unique + contraintes.

### Commandes
```bash
cd dbt
dbt deps
dbt debug
dbt build          # run + test
dbt run --select features
dbt test --select marts.trainset
```
