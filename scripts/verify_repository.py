"""Check archived factorial completeness and local relative Markdown links."""
import json
import math
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
summary = json.loads((root/'results/generator_attribution/summary.json').read_text(encoding='utf-8'))
rows = summary['runs']
expected = {(seed, arm) for seed in [42, 43, 44, 45] for arm in ['baseline', 'single_residual', 'shared_loop2', 'independent2']}
assert {(r['seed'], r['arm']) for r in rows} == expected
for row in rows:
    for split in ['val', 'test']:
        for variant in ['raw', 'centered', 'asymmetric']:
            m = row['evaluation'][split][variant]
            assert all(math.isfinite(m[k]) for k in ['MAE', 'CRPS', 'coverage90', 'width90'])
            assert 0 <= m['coverage90'] <= 1 and m['width90'] >= 0
            if variant != 'raw':
                assert abs(m['MAE']-m['TFT_point_MAE']) < 1e-8
for path in root.rglob('*.md'):
    if '.git' in path.parts:
        continue
    for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
        if '://' in target or target.startswith('#'):
            continue
        assert (path.parent/target.split('#')[0]).exists(), (str(path), target)
print('PASS: 16 training runs, 48 primary evaluations, center invariants, Markdown links')
