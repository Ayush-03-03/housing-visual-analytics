# Housing & Affordability in England and Wales, 2011–2021

A visual analytics study of how housing tenure changed across the **325 local authority districts (LADs)** of England and Wales between the 2011 and 2021 Censuses, with a Bayesian forecast to 2030.

Built for the Visual Analytics unit of the MSc Data Science at the University of Bristol (solo project, 2026). Python does the data pipeline and modelling; three coordinated Tableau dashboards present the results.

**[View the live interactive dashboard on Tableau Public →](https://public.tableau.com/app/profile/ayush.bhadauria1328/viz/HousingAffordabilityinEnglandandWales20112021/Dashboard1)**

![Overview dashboard: private-rent level and change maps with a linked tenure breakdown](docs/dashboard_overview.png)

## Key findings

- **Private renting rose in 324 of 325 LADs** (mean +3.5 percentage points; largest +12.4 points in the City of London).
- **Owner-occupation fell in 315 LADs** (mean −2.1 points), most sharply in outer London and commuter areas (Watford −6.5 points).
- **London is structurally different.** The 33 London boroughs form a separate cluster in both PCA and t-SNE, and the cluster held across every t-SNE seed and perplexity tested.
- **Seven LADs are projected to exceed a 40% private-rent share by 2030**, with a mean 95% credible-interval half-width of ±2.4 points.

![t-SNE of the 18-feature housing profile, coloured by private-rent share](docs/tsne_clusters.png)

## Method

1. **Data reconciliation.** Seven ONS Census tables (four from 2011, three from 2021) were joined on 2021 LAD codes. LAD boundaries changed between the censuses, so 2011 areas were mapped to their 2021 successors with the ONS lookup and household counts were summed before percentages were recalculated (for example, Dorset merges five 2011 LADs).
2. **Feature engineering.** 22 percentage and change indicators, so that LADs of very different sizes can be compared.
3. **Dimensionality reduction.** PCA (PC1 explains 58.2% of variance, PC1+PC2 70.5%) and t-SNE (perplexity 30, PCA initialisation, fixed seed) on 18 standardised features.
4. **Bayesian forecast.** Bayesian Ridge regression on seven 2011 predictors forecasts 2030 private-rent and ownership shares, with 95% credible intervals from the posterior standard deviation. The 2030 inputs assume each LAD continues its 2011–2021 trend.
5. **Evaluation.** A user test with a participant found a dashboard filter bug that blocked map clicks for most LADs and that self-testing had missed. It was fixed before submission.

## Run it

```bash
pip install -r requirements.txt
python housing_analysis.py
```

The script reads the raw Census tables in `data/raw/` and writes all modelling outputs to `Processed/`. The committed `Processed/` files are the ones the dashboards use; re-running the script reproduces them exactly.

## Repository structure

```
housing_analysis.py      Data pipeline, PCA, t-SNE and Bayesian forecast
requirements.txt
data/raw/
  lad_lookup.csv         ONS LAD 2011 → 2021 lookup
  2011/                  QS405EW tenure, QS407EW rooms, QS113EW household composition, QS203EW country of birth
  2021/                  TS054 tenure, TS052 occupancy, TS044 accommodation type (LAD-level CSVs)
Processed/               Outputs: master dataset, PCA, t-SNE, Bayesian predictions, Tableau extract
docs/                    Dashboard images
```

The Tableau workbook is not stored here because of its size; the dashboards are published on [Tableau Public](https://public.tableau.com/app/profile/ayush.bhadauria1328/viz/HousingAffordabilityinEnglandandWales20112021/Dashboard1).

## Data source

Census 2011 and Census 2021 tables from the Office for National Statistics, downloaded via Nomis. Source: Office for National Statistics, licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## Tools

Python (pandas, NumPy, scikit-learn), Tableau.
