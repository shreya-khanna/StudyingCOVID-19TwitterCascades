from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from urllib import parse, request

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'


def normalize_text(text):
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+|#\w+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return ' '.join(text.split())


def text_similarity(a, b):
    a_norm = normalize_text(a)
    b_norm = normalize_text(b)
    if not a_norm and not b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0
    a_tokens = set(a_norm.split())
    b_tokens = set(b_norm.split())
    jaccard = len(a_tokens & b_tokens) / len(a_tokens | b_tokens)
    seq = SequenceMatcher(None, a_norm, b_norm).ratio()
    return max(jaccard, seq)


def keyword_harm_score(text):
    t = normalize_text(text)
    if not t:
        return 0.0
    harm_words = {
        'religion': ['muslim', 'christian', 'jew', 'hindu', 'islam', 'church', 'temple', 'mosque', 'religion'],
        'gender': ['women', 'men', 'girl', 'boy', 'misog', 'slut', 'whore', 'feminist', 'she', 'he'],
        'identity': ['immigrant', 'asian', 'black', 'white', 'race', 'ethnic', 'nationality', 'illegal', 'alien'],
        'hostility': ['idiot', 'liar', 'evil', 'fraud', 'scam', 'hoax', 'monster', 'threat', 'kill']
    }
    score = 0.0
    for words in harm_words.values():
        hits = sum(1 for w in words if w in t)
        score += min(0.5, 0.08 * hits)
    return min(1.0, score)


def moder8r_scores(text):
    api_key = os.getenv('MODER8R_API_KEY')
    api_url = os.getenv('MODER8R_API_URL', 'https://moder8r.app/api/v1/moderate')
    if not api_key or not text or len(normalize_text(text)) < 5:
        return {
            'toxicity': 0.0,
            'identity_attack': 0.0,
            'insult': 0.0,
            'profanity': 0.0,
            'threat': 0.0,
            'religion': 0.0,
            'gender': 0.0,
            'fallback_used': True,
        }

    payload = {'text': text}
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }

    def pick_score(payload_obj, names):
        if isinstance(payload_obj, dict):
            for key in names:
                if key in payload_obj:
                    value = payload_obj[key]
                    if isinstance(value, (int, float)):
                        return float(value)
                    if isinstance(value, dict):
                        for subkey in ('score', 'value', 'probability', 'toxicity'):
                            if subkey in value:
                                return float(value[subkey])
                    if isinstance(value, list) and value:
                        return float(value[0])
        return 0.0

    try:
        req = request.Request(
            api_url,
            data=json.dumps(payload).encode('utf-8'),
            headers=headers,
            method='POST',
        )
        with request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode('utf-8'))

        result = data.get('result', data)
        return {
            'toxicity': pick_score(result, ('toxicity', 'toxic', 'score')),
            'identity_attack': pick_score(result, ('identity_attack', 'identityAttack', 'harassment')),
            'insult': pick_score(result, ('insult', 'abuse')),
            'profanity': pick_score(result, ('profanity', 'swearing')),
            'threat': pick_score(result, ('threat', 'violence')),
            'religion': pick_score(result, ('religion', 'religious_hate')),
            'gender': pick_score(result, ('gender', 'misogyny', 'sexism')),
            'fallback_used': False,
        }
    except Exception:
        return {
            'toxicity': 0.0,
            'identity_attack': 0.0,
            'insult': 0.0,
            'profanity': 0.0,
            'threat': 0.0,
            'religion': 0.0,
            'gender': 0.0,
            'fallback_used': True,
        }


def build_pilot_pairs():
    propagation = pd.read_csv(DATA_DIR / 'claim_propagation' / 'claim_propagation.csv')
    covid = propagation[propagation['group'].isin([0, 1])].copy()
    covid['create_date'] = pd.to_datetime(covid['create_date'], errors='coerce')
    covid['like_count'] = pd.to_numeric(covid['like_count'], errors='coerce').fillna(0)
    covid['retweet_count'] = pd.to_numeric(covid['retweet_count'], errors='coerce').fillna(0)

    claim_summary = (
        covid.groupby('claim_number')
        .agg(max_depth=('depth', 'max'), rows=('depth', 'size'))
        .reset_index()
        .sort_values(['max_depth', 'rows'], ascending=[False, False])
    )

    pilot_claims = claim_summary.head(12)['claim_number'].tolist()
    pilot = covid[covid['claim_number'].isin(pilot_claims)].copy()
    pilot = pilot.sort_values(['claim_number', 'depth', 'create_date'])

    rows = []
    for claim_number, claim_df in pilot.groupby('claim_number'):
        by_id = {int(row['tweet_id']): row for _, row in claim_df.iterrows()}
        for _, child in claim_df.iterrows():
            parent_id = child['parent_id']
            if pd.isna(parent_id) or int(parent_id) == 0:
                continue
            parent_id = int(parent_id)
            if parent_id not in by_id:
                continue
            parent = by_id[parent_id]
            parent_text = parent['post_text']
            child_text = child['post_text']
            sim = text_similarity(parent_text, child_text)
            semantic_change = 1.0 - sim

            p_scores = moder8r_scores(parent_text)
            c_scores = moder8r_scores(child_text)

            harm_delta = (
                max(0.0, c_scores['toxicity'] - p_scores['toxicity'])
                + max(0.0, c_scores['identity_attack'] - p_scores['identity_attack'])
                + max(0.0, c_scores['insult'] - p_scores['insult'])
                + max(0.0, c_scores['profanity'] - p_scores['profanity'])
                + max(0.0, c_scores['threat'] - p_scores['threat'])
            )

            if p_scores['fallback_used'] or c_scores['fallback_used']:
                harm_delta += max(0.0, keyword_harm_score(child_text) - keyword_harm_score(parent_text))

            engagement = float(child['like_count']) + 3.0 * float(child['retweet_count'])
            engagement_score = min(1.0, engagement / 5000.0)
            intensity = 0.45 * harm_delta + 0.35 * semantic_change + 0.20 * engagement_score

            rows.append({
                'claim_number': claim_number,
                'tweet_id': child['tweet_id'],
                'parent_id': parent_id,
                'depth': int(child['depth']),
                'parent_depth': int(parent['depth']),
                'text_similarity': sim,
                'semantic_change': semantic_change,
                'toxicity_delta': harm_delta,
                'engagement_score': engagement_score,
                'intensity': intensity,
                'parent_text': parent_text,
                'child_text': child_text,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(ROOT / 'data' / 'pilot_intensity_sample.csv', index=False)
    return out, claim_summary


def main():
    sample, claim_summary = build_pilot_pairs()
    api_key = os.getenv('MODER8R_API_KEY')
    print('Moder8r API configured:', 'yes' if api_key else 'no (using heuristic fallback)')
    print('Pilot sample parent-child pairs:', len(sample))
    print('\nTop claims in pilot sample:')
    print(claim_summary.head(10).to_string(index=False))

    if sample.empty:
        print('No valid propagation pairs found for the sample.')
        return

    d4_d5 = sample[sample['depth'].isin([4, 5])]
    if not d4_d5.empty:
        print('\nDepth 4 and 5 summary:')
        print(
            d4_d5.groupby('depth')
            .agg(
                avg_intensity=('intensity', 'mean'),
                avg_semantic_change=('semantic_change', 'mean'),
                avg_similarity=('text_similarity', 'mean'),
                n=('intensity', 'size'),
            )
            .round(3)
            .to_string()
        )

    print('\nHighest intensity sample pairs:')
    print(
        sample.sort_values('intensity', ascending=False)
        [['claim_number', 'depth', 'text_similarity', 'semantic_change', 'toxicity_delta', 'engagement_score', 'intensity']]
        .head(10)
        .round(3)
        .to_string(index=False)
    )

    print('\nRetweet-like low-intensity examples:')
    low = sample[sample['text_similarity'] >= 0.9].sort_values('intensity').head(10)
    if low.empty:
        print('No retweet-like examples found in this sample.')
    else:
        print(low[['claim_number', 'depth', 'text_similarity', 'semantic_change', 'intensity']].round(3).to_string(index=False))

    print('\nInterpretation:')
    print('- similarity near 1.0 and low semantic change => likely simple repost / copy')
    print('- lower similarity with stronger toxicity_delta => meaningful transformation and escalation')
    print('- depth 4 and 5 are the critical points for detecting escalation before scaling further')


if __name__ == '__main__':
    main()
