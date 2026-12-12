"""Recompute aggregate result tables from archived per-seed evaluation records."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/'results/generator_attribution/summary.json').read_text(encoding='utf-8'))
print('architecture,variant,n,MAE,CRPS,CRPS_sample_std,coverage90,width90,energy,variogram,peak_MAE')
for arm in ['baseline', 'single_residual', 'shared_loop2', 'independent2']:
    for variant in ['raw', 'centered', 'asymmetric']:
        rows = [r['evaluation']['test'][variant] for r in data['runs'] if r['arm'] == arm]
        if len(rows) != 4:
            raise ValueError(f'Expected four seeds: {arm}')
        values = [statistics.mean(r[k] for r in rows) for k in ['MAE', 'CRPS', 'coverage90', 'width90', 'energy_score', 'variogram', 'peak_MAE']]
        values.insert(2, statistics.stdev(r['CRPS'] for r in rows))
        print(f'{arm},{variant},4,' + ','.join(f'{v:.6f}' for v in values))
