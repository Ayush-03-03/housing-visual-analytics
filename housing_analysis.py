import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import BayesianRidge

warnings.filterwarnings('ignore')

DATA_2011 = "data/raw/2011/"
DATA_2021 = "data/raw/2021/"
OUT       = "Processed/"
os.makedirs(OUT, exist_ok=True)


print("Loading raw data...")

tenure_11 = pd.read_csv(DATA_2011 + "QS405EW tenure.csv")
rooms_11  = pd.read_csv(DATA_2011 + "QS407EW rooms.csv")
hh_11     = pd.read_csv(DATA_2011 + "QS113EW household composition.csv")
birth_11  = pd.read_csv(DATA_2011 + "QS203EW country of birth.csv")

tenure_21 = pd.read_csv(DATA_2021 + "ts054_tenure_ltla.csv")
occ_21    = pd.read_csv(DATA_2021 + "ts052_occupancy_ltla.csv")
acc_21    = pd.read_csv(DATA_2021 + "ts044_accommodation_ltla.csv")

lookup_raw = pd.read_csv("data/raw/lad_lookup.csv", encoding='utf-8-sig')

print(f"  2011 tables: tenure={len(tenure_11)}, rooms={len(rooms_11)}, hh={len(hh_11)}, birth={len(birth_11)}")
print(f"  2021 tables: tenure={len(tenure_21)}, occupancy={len(occ_21)}, accommodation={len(acc_21)}")
print(f"  Lookup: {len(lookup_raw)}")


print("\nMissing value report...")

raw = {
    "QS405EW_tenure_2011":      tenure_11,
    "QS407EW_rooms_2011":       rooms_11,
    "QS113EW_household_2011":   hh_11,
    "QS203EW_birth_2011":       birth_11,
    "TS054_tenure_2021":        tenure_21,
    "TS052_occupancy_2021":     occ_21,
    "TS044_accommodation_2021": acc_21,
}

rows = []
for name, df in raw.items():
    n_missing = df.isnull().sum().sum()
    pct = round(n_missing / (df.shape[0] * df.shape[1]) * 100, 2)
    rows.append({
        "Dataset": name, "Rows": df.shape[0], "Columns": df.shape[1],
        "Missing_Values": n_missing, "Missing_%": pct
    })
    print(f"  {name}: {n_missing} missing ({pct}%)")

pd.DataFrame(rows).to_csv(OUT + "missing_value_report.csv", index=False)


print("\nCleaning...")

lookup = lookup_raw.copy()
lookup.columns = lookup.columns.str.strip()
lookup = lookup[['LAD11CD', 'LAD11NM', 'LAD21CD', 'LAD21NM']].drop_duplicates()

t11 = tenure_11[tenure_11['Rural Urban'] == 'Total'].copy()
t11 = t11.rename(columns={
    'geography code': 'LAD11CD',
    'geography': 'area_name_2011',
    'Tenure: All categories: Tenure; measures: Value': 'total_households_2011',
    'Tenure: Owned: Total; measures: Value': 'owned_2011',
    'Tenure: Social rented: Total; measures: Value': 'social_rented_2011',
    'Tenure: Private rented: Total; measures: Value': 'private_rented_2011',
    'Tenure: Living rent free; measures: Value': 'rent_free_2011',
    'Tenure: Shared ownership (part owned and part rented); measures: Value': 'shared_ownership_2011',
})
t11 = t11[['LAD11CD', 'area_name_2011', 'total_households_2011',
           'owned_2011', 'social_rented_2011', 'private_rented_2011',
           'shared_ownership_2011', 'rent_free_2011']]

r11 = rooms_11[rooms_11['Rural Urban'] == 'Total'].copy()
r11 = r11.rename(columns={
    'geography code': 'LAD11CD',
    'Rooms: All categories: Number of rooms; measures: Value': 'total_rooms_households_2011',
    'Rooms: 1 room; measures: Value': 'rooms_1_2011',
    'Rooms: 2 rooms; measures: Value': 'rooms_2_2011',
    'Rooms: 3 rooms; measures: Value': 'rooms_3_2011',
    'Rooms: 4 rooms; measures: Value': 'rooms_4_2011',
    'Rooms: 5 rooms; measures: Value': 'rooms_5_2011',
    'Rooms: 6 rooms; measures: Value': 'rooms_6_2011',
    'Rooms: 7 rooms; measures: Value': 'rooms_7_2011',
    'Rooms: 8 rooms; measures: Value': 'rooms_8_2011',
    'Rooms: 9 or more rooms; measures: Value': 'rooms_9plus_2011',
})
r11 = r11[['LAD11CD', 'total_rooms_households_2011', 'rooms_1_2011',
           'rooms_2_2011', 'rooms_3_2011', 'rooms_4_2011', 'rooms_5_2011',
           'rooms_6_2011', 'rooms_7_2011', 'rooms_8_2011', 'rooms_9plus_2011']]

h11 = hh_11[hh_11['Rural Urban'] == 'Total'].copy()
h11 = h11.rename(columns={
    'geography code': 'LAD11CD',
    'Household Composition: All categories: Household composition; measures: Value': 'total_households_comp_2011',
    'Household Composition: One person household: Total; measures: Value': 'one_person_hh_2011',
    'Household Composition: One family only: Total; measures: Value': 'one_family_hh_2011',
    'Household Composition: One family only: Lone parent: Total; measures: Value': 'lone_parent_hh_2011',
    'Household Composition: Other household types: Total; measures: Value': 'other_hh_2011',
})
h11 = h11[['LAD11CD', 'total_households_comp_2011', 'one_person_hh_2011',
           'one_family_hh_2011', 'lone_parent_hh_2011', 'other_hh_2011']]

b11 = birth_11[birth_11['Rural Urban'] == 'Total'].copy()
b11 = b11.rename(columns={
    'geography code': 'LAD11CD',
    'Country of Birth: All categories: Country of birth; measures: Value': 'total_pop_2011',
    'Country of Birth: Europe: United Kingdom: Total; measures: Value': 'born_uk_2011',
})
b11 = b11[['LAD11CD', 'total_pop_2011', 'born_uk_2011']]
b11['born_non_uk_2011'] = b11['total_pop_2011'] - b11['born_uk_2011']

t21 = tenure_21.rename(columns={
    'geography code': 'LAD21CD',
    'geography': 'area_name',
    'Tenure of household: Total: All households': 'total_households_2021',
    'Tenure of household: Owned': 'owned_2021',
    'Tenure of household: Social rented': 'social_rented_2021',
    'Tenure of household: Private rented': 'private_rented_2021',
    'Tenure of household: Lives rent free': 'rent_free_2021',
    'Tenure of household: Shared ownership': 'shared_ownership_2021',
})
t21 = t21[['LAD21CD', 'area_name', 'total_households_2021',
           'owned_2021', 'social_rented_2021', 'private_rented_2021',
           'shared_ownership_2021', 'rent_free_2021']]

o21 = occ_21.rename(columns={
    'geography code': 'LAD21CD',
    'Occupancy rating for bedrooms: Total: All households': 'total_occ_2021',
    'Occupancy rating for bedrooms: Occupancy rating of bedrooms: -1': 'occ_minus1_2021',
    'Occupancy rating for bedrooms: Occupancy rating of bedrooms: -2 or less': 'occ_minus2plus_2021',
    'Occupancy rating for bedrooms: Occupancy rating of bedrooms: 0': 'occ_zero_2021',
    'Occupancy rating for bedrooms: Occupancy rating of bedrooms: +1': 'occ_plus1_2021',
    'Occupancy rating for bedrooms: Occupancy rating of bedrooms: +2 or more': 'occ_plus2plus_2021',
})
o21 = o21[['LAD21CD', 'total_occ_2021', 'occ_minus1_2021',
           'occ_minus2plus_2021', 'occ_zero_2021', 'occ_plus1_2021', 'occ_plus2plus_2021']]

a21 = acc_21.rename(columns={
    'geography code': 'LAD21CD',
    'Accommodation type: Total: All households': 'total_acc_2021',
    'Accommodation type: Detached': 'detached_2021',
    'Accommodation type: Semi-detached': 'semi_detached_2021',
    'Accommodation type: Terraced': 'terraced_2021',
    'Accommodation type: In a purpose-built block of flats or tenement': 'flats_2021',
})
a21 = a21[['LAD21CD', 'total_acc_2021', 'detached_2021',
           'semi_detached_2021', 'terraced_2021', 'flats_2021']]


print("\nGeography matching (2011 -> 2021)...")

t11m = t11.merge(lookup[['LAD11CD','LAD21CD','LAD21NM']], on='LAD11CD', how='inner')
r11m = r11.merge(lookup[['LAD11CD','LAD21CD']],            on='LAD11CD', how='inner')
h11m = h11.merge(lookup[['LAD11CD','LAD21CD']],            on='LAD11CD', how='inner')
b11m = b11.merge(lookup[['LAD11CD','LAD21CD']],            on='LAD11CD', how='inner')


def agg_to_2021(df, key='LAD21CD'):
    nums = df.select_dtypes(include='number').columns.tolist()
    return df.groupby(key)[nums].sum().reset_index()


t11g = agg_to_2021(t11m)
r11g = agg_to_2021(r11m)
h11g = agg_to_2021(h11m)
b11g = agg_to_2021(b11m)

print(f"  Aggregated 2011 tables: tenure={len(t11g)}, rooms={len(r11g)}, hh={len(h11g)}, birth={len(b11g)}")


print("\nBuilding master dataset...")

master = t21.copy()
master = master.merge(o21,  on='LAD21CD', how='inner')
master = master.merge(a21,  on='LAD21CD', how='inner')
master = master.merge(t11g, on='LAD21CD', how='inner')
master = master.merge(r11g, on='LAD21CD', how='inner')
master = master.merge(h11g, on='LAD21CD', how='inner')
master = master.merge(b11g, on='LAD21CD', how='inner')

print(f"  Master: {master.shape[0]} LADs x {master.shape[1]} columns")


print("\nFeature engineering...")

master['pct_owned_2021']        = master['owned_2021']          / master['total_households_2021'] * 100
master['pct_social_2021']       = master['social_rented_2021']  / master['total_households_2021'] * 100
master['pct_private_rent_2021'] = master['private_rented_2021'] / master['total_households_2021'] * 100
master['pct_shared_own_2021']   = master['shared_ownership_2021'] / master['total_households_2021'] * 100
master['pct_rent_free_2021']    = master['rent_free_2021']      / master['total_households_2021'] * 100

master['pct_owned_2011']        = master['owned_2011']          / master['total_households_2011'] * 100
master['pct_social_2011']       = master['social_rented_2011']  / master['total_households_2011'] * 100
master['pct_private_rent_2011'] = master['private_rented_2011'] / master['total_households_2011'] * 100
master['pct_shared_own_2011']   = master['shared_ownership_2011'] / master['total_households_2011'] * 100

master['change_owned']        = master['pct_owned_2021']        - master['pct_owned_2011']
master['change_private_rent'] = master['pct_private_rent_2021'] - master['pct_private_rent_2011']
master['change_social']       = master['pct_social_2021']       - master['pct_social_2011']

master['pct_overcrowded_2021']    = (master['occ_minus1_2021'] + master['occ_minus2plus_2021']) / master['total_occ_2021'] * 100
master['pct_under_occupied_2021'] = (master['occ_plus1_2021']  + master['occ_plus2plus_2021'])  / master['total_occ_2021'] * 100

master['pct_small_homes_2011'] = (master['rooms_1_2011'] + master['rooms_2_2011'] + master['rooms_3_2011']) / master['total_rooms_households_2011'] * 100

master['pct_detached_2021'] = master['detached_2021'] / master['total_acc_2021'] * 100
master['pct_flats_2021']    = master['flats_2021']    / master['total_acc_2021'] * 100
master['pct_terraced_2021'] = master['terraced_2021'] / master['total_acc_2021'] * 100

master['pct_lone_parent_2011'] = master['lone_parent_hh_2011'] / master['total_households_comp_2011'] * 100
master['pct_one_person_2011']  = master['one_person_hh_2011']  / master['total_households_comp_2011'] * 100

master['pct_non_uk_born_2011'] = master['born_non_uk_2011'] / master['total_pop_2011'] * 100

float_cols = master.select_dtypes(include='float').columns
master[float_cols] = master[float_cols].round(2)

print(f"  change_private_rent: {master['change_private_rent'].min():.1f} to {master['change_private_rent'].max():.1f}")
print(f"  change_owned:        {master['change_owned'].min():.1f} to {master['change_owned'].max():.1f}")

master.to_csv(OUT + "master_housing_data.csv", index=False)


print("\nBayesian Ridge regression...")

features = [
    'pct_owned_2011', 'pct_social_2011', 'pct_private_rent_2011',
    'pct_small_homes_2011', 'pct_lone_parent_2011',
    'pct_one_person_2011', 'pct_non_uk_born_2011'
]

bayes_df = master[['LAD21CD', 'area_name'] + features +
                  ['pct_private_rent_2021', 'pct_owned_2021']].dropna()

X = bayes_df[features].values
y_priv = bayes_df['pct_private_rent_2021'].values
y_own  = bayes_df['pct_owned_2021'].values

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

model_priv = BayesianRidge(max_iter=500)
model_priv.fit(Xs, y_priv)
fit_priv, sd_priv_now = model_priv.predict(Xs, return_std=True)

shift = np.array([
    master['pct_owned_2021'].mean()        - master['pct_owned_2011'].mean(),
    master['pct_social_2021'].mean()       - master['pct_social_2011'].mean(),
    master['pct_private_rent_2021'].mean() - master['pct_private_rent_2011'].mean(),
    0, 0, 0, 0
])

X_2030 = scaler.transform(X + shift)
pred_priv_30, sd_priv_30 = model_priv.predict(X_2030, return_std=True)

model_own = BayesianRidge(max_iter=500)
model_own.fit(Xs, y_own)
pred_own_30, sd_own_30 = model_own.predict(X_2030, return_std=True)

bayes_out = bayes_df[['LAD21CD', 'area_name']].copy()
bayes_out['actual_private_rent_2011']     = bayes_df['pct_private_rent_2011'].values
bayes_out['actual_private_rent_2021']     = y_priv
bayes_out['fitted_private_rent_2021']     = fit_priv.round(2)
bayes_out['pred_private_rent_2030']       = pred_priv_30.round(2)
bayes_out['pred_private_rent_2030_lower'] = (pred_priv_30 - 1.96 * sd_priv_30).round(2)
bayes_out['pred_private_rent_2030_upper'] = (pred_priv_30 + 1.96 * sd_priv_30).round(2)
bayes_out['actual_owned_2021']            = y_own
bayes_out['pred_owned_2030']              = pred_own_30.round(2)
bayes_out['pred_owned_2030_lower']        = (pred_own_30 - 1.96 * sd_own_30).round(2)
bayes_out['pred_owned_2030_upper']        = (pred_own_30 + 1.96 * sd_own_30).round(2)

clip_cols = [c for c in bayes_out.columns if 'pred' in c or 'fitted' in c]
bayes_out[clip_cols] = bayes_out[clip_cols].clip(0, 100)

bayes_out.to_csv(OUT + "bayesian_predictions.csv", index=False)

print(f"  Trained on {len(bayes_df)} LADs")
print(f"  R^2 private rent: {model_priv.score(Xs, y_priv):.3f}")
print(f"  R^2 owned:        {model_own.score(Xs, y_own):.3f}")


print("\nPCA...")

pca_features = [
    'pct_owned_2021', 'pct_private_rent_2021', 'pct_social_2021',
    'pct_overcrowded_2021', 'pct_under_occupied_2021',
    'pct_flats_2021', 'pct_detached_2021', 'pct_terraced_2021',
    'pct_owned_2011', 'pct_private_rent_2011', 'pct_social_2011',
    'change_private_rent', 'change_owned', 'change_social',
    'pct_small_homes_2011', 'pct_lone_parent_2011',
    'pct_one_person_2011', 'pct_non_uk_born_2011'
]

proj_df = master[['LAD21CD', 'area_name'] + pca_features].dropna()
Xp = StandardScaler().fit_transform(proj_df[pca_features].values)

pca = PCA(n_components=5, random_state=42)
pcs = pca.fit_transform(Xp)

var = pca.explained_variance_ratio_ * 100
for i, v in enumerate(var):
    print(f"  PC{i+1}: {v:.1f}%")
print(f"  Total PC1+PC2: {var[0] + var[1]:.1f}%")

loadings = pd.DataFrame(
    pca.components_.T, index=pca_features,
    columns=[f'PC{i+1}' for i in range(5)]
).round(3)
loadings.to_csv(OUT + "pca_loadings.csv")

pca_out = proj_df[['LAD21CD', 'area_name']].copy()
for i in range(5):
    pca_out[f'PC{i+1}'] = pcs[:, i].round(4)
pca_out['pct_private_rent_2021'] = proj_df['pct_private_rent_2021'].values
pca_out['change_private_rent']   = proj_df['change_private_rent'].values
pca_out['pct_overcrowded_2021']  = proj_df['pct_overcrowded_2021'].values
pca_out.to_csv(OUT + "pca_output.csv", index=False)

pd.DataFrame({
    'Component': [f'PC{i+1}' for i in range(5)],
    'Variance_Explained_%': var.round(2),
    'Cumulative_%': np.cumsum(var).round(2)
}).to_csv(OUT + "pca_variance_explained.csv", index=False)


print("\nt-SNE...")

tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto',
            init='pca', random_state=42, max_iter=1000)
ts = tsne.fit_transform(Xp)

tsne_out = proj_df[['LAD21CD', 'area_name']].copy()
tsne_out['tSNE1'] = ts[:, 0].round(4)
tsne_out['tSNE2'] = ts[:, 1].round(4)
tsne_out['pct_private_rent_2021'] = proj_df['pct_private_rent_2021'].values
tsne_out['change_private_rent']   = proj_df['change_private_rent'].values
tsne_out['pct_overcrowded_2021']  = proj_df['pct_overcrowded_2021'].values
tsne_out['pct_owned_2021']        = proj_df['pct_owned_2021'].values
tsne_out.to_csv(OUT + "tsne_output.csv", index=False)


print("\nTableau export...")

tableau_cols = [
    'LAD21CD', 'area_name',
    'total_households_2021',
    'pct_owned_2021', 'pct_private_rent_2021', 'pct_social_2021',
    'pct_shared_own_2021', 'pct_rent_free_2021',
    'total_households_2011',
    'pct_owned_2011', 'pct_private_rent_2011', 'pct_social_2011',
    'change_private_rent', 'change_owned', 'change_social',
    'pct_overcrowded_2021', 'pct_under_occupied_2021',
    'pct_detached_2021', 'pct_flats_2021', 'pct_terraced_2021',
    'pct_lone_parent_2011', 'pct_one_person_2011',
    'pct_small_homes_2011', 'pct_non_uk_born_2011'
]
master[tableau_cols].to_csv(OUT + "tableau_housing_main.csv", index=False)

print(f"\nDone. Output files in {OUT}:")
for f in sorted(os.listdir(OUT)):
    sz = os.path.getsize(OUT + f)
    print(f"  {f:<42} {sz:>8,} bytes")
