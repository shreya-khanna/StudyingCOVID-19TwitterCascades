import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sample = pd.read_csv(ROOT / 'data' / 'offline_intensity_sample.csv')

# Claims and posts at each depth
print('Claims and posts contributing at each depth:')
for d in sorted(sample['depth'].unique()):
    sub = sample[sample['depth']==d]
    n_claims = sub['claim_number'].nunique()
    print(f'  Depth {d}: {len(sub):,} pairs across {n_claims} claims')

print()
# Toxicity/harassment/hate/violence/profanity/negativity at depths 1-2 vs 4-6
shallow = sample[sample['depth'].isin([1,2])]
deep = sample[sample['depth'].isin([4,5,6])]

cols = [
    ('child_toxicity','Toxicity'),
    ('child_harassment','Harassment'),
    ('child_hate','Hate'),
    ('child_violence','Violence'),
    ('child_profanity','Profanity'),
    ('child_negative_emotion','Negativity (VADER)'),
]

for col, label in cols:
    s_mean = shallow[col].mean()
    d_mean = deep[col].mean()
    s_std = shallow[col].std()
    d_std = deep[col].std()
    t, p = stats.ttest_ind(shallow[col].dropna(), deep[col].dropna(), equal_var=False)
    sig = '**' if p < 0.01 else ('*' if p < 0.05 else 'ns')
    print(f'{label}: shallow={s_mean:.4f}(sd={s_std:.4f}), deep={d_mean:.4f}(sd={d_std:.4f}), t={t:.3f}, p={p:.4f} {sig}')

print()

# Task 4.4: Only claims that reach depth >= 4
claims_deep = sample.groupby('claim_number')['depth'].max()
deep_claim_ids = claims_deep[claims_deep >= 4].index
sub_deep_claims = sample[sample['claim_number'].isin(deep_claim_ids)]
print(f'Claims reaching depth>=4: {len(deep_claim_ids)}')
print(f'Pairs within those claims: {len(sub_deep_claims)}')
shallow_dc = sub_deep_claims[sub_deep_claims['depth'].isin([1,2])]
deep_dc = sub_deep_claims[sub_deep_claims['depth'].isin([4,5,6])]
print('Within depth>=4 claims:')
for col, label in [('child_toxicity','Toxicity'),('old_composite_intensity','Composite')]:
    s = shallow_dc[col].mean()
    d2 = deep_dc[col].mean()
    t2, p2 = stats.ttest_ind(shallow_dc[col].dropna(), deep_dc[col].dropna(), equal_var=False)
    print(f'  {label}: shallow_mean={s:.4f}, deep_mean={d2:.4f}, t={t2:.3f}, p={p2:.4f}')

print()

# Task 4.5: Engagement stats
cp = pd.read_csv(ROOT / 'data' / 'claim_propagation' / 'claim_propagation.csv', low_memory=False)
covid = cp[cp['group'].isin([0,1])].copy()
covid['depth'] = pd.to_numeric(covid['depth'], errors='coerce').fillna(0).astype(int)
covid['like_count'] = pd.to_numeric(covid['like_count'], errors='coerce').fillna(0)
covid['retweet_count'] = pd.to_numeric(covid['retweet_count'], errors='coerce').fillna(0)
non_orig = covid[covid['depth'] >= 1]

print('Engagement stats by depth:')
for d in sorted(non_orig['depth'].unique()):
    sub = non_orig[non_orig['depth']==d]
    n_claims = sub['claim_number'].nunique()
    pct_zero_like = (sub['like_count']==0).mean()*100
    pct_zero_rt = (sub['retweet_count']==0).mean()*100
    mean_l = sub['like_count'].mean()
    med_l = sub['like_count'].median()
    mean_rt = sub['retweet_count'].mean()
    med_rt = sub['retweet_count'].median()
    flag = ' <-- ONLY 3 CLAIMS' if d==6 else ''
    print(f'  D{d}: n={len(sub):,}, claims={n_claims}, zero_likes={pct_zero_like:.1f}%, zero_rts={pct_zero_rt:.1f}%, mean_likes={mean_l:.2f}, med_likes={med_l:.0f}, mean_rts={mean_rt:.2f}, med_rts={med_rt:.0f}{flag}')
