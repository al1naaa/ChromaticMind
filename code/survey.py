"""Summarize a private Google Forms export. Only aggregate counts leave the function."""
import csv
from collections import Counter

import io
import json
from pathlib import Path
import zipfile

import pandas as pd
SURVEY_EMOTIONS = ['Happiness', 'Sadness', 'Fear', 'Anger', 'Calmness', 'Romance', 'Loneliness', 'Tension', 'Neutral']


def inspect_survey(path: Path) -> dict:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            member = next(n for n in z.namelist() if n.lower().endswith('.csv'))
            rows = list(csv.reader(io.TextIOWrapper(z.open(member), encoding='utf-8-sig')))
    else:
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.reader(f))
    header, *answers = rows
    if len(header) < 28 or not header[1].startswith('Options'):
        raise ValueError('Unexpected survey schema; verify the consent and five scene columns.')
    eligible = [r for r in answers if r[1].strip() == 'Yes, I agree to participate.']
    if not eligible:
        raise ValueError("No consenting responses found.")
    records = []
    for participant, row in enumerate(eligible, 1):
        for scene in range(5):
            j = 4 + 4*scene
            selected = {v.strip() for v in row[j+1].split(';') if v.strip()}
            records.append({'participant': participant, 'scene': f'S{scene+1}', 'perceived_color': row[j],
                            'intensity': int(row[j+2].split()[0]), 'emotion_selection': ';'.join(sorted(selected)),
                            **{emo: int(emo in selected) for emo in SURVEY_EMOTIONS}})
    frame = pd.DataFrame(records)
    stats = {'total_submissions': len(answers), 'consenting_submissions': len(eligible),
             'excluded_nonconsent': len(answers)-len(eligible), 'distinct_scenes': 5, 'scene_ratings': len(frame),
             'age_groups': dict(Counter(row[2] for row in eligible)), 'color_influence_opinion': dict(Counter(row[24] for row in eligible)),
             'individual_differences_opinion': dict(Counter(row[27] for row in eligible)),
             'emotion_counts': frame.groupby('scene')[SURVEY_EMOTIONS].sum().astype(int).to_dict(orient='index'),
             'mean_intensity': frame.groupby('scene').intensity.mean().round(3).to_dict(),
             'color_counts': pd.crosstab(frame.scene, frame.perceived_color).to_dict(orient='index')}
    return stats


if __name__=="__main__":
    import sys
    print(json.dumps(inspect_survey(Path(sys.argv[1])),indent=2))
