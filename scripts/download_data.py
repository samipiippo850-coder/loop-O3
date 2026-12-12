"""Download UCI archive; no credentials or platform-specific workspace required."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='data/raw/beijing.zip')
args = parser.parse_args()
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
url = 'https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip'
if not path.exists():
    urllib.request.urlretrieve(url, path)
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(path, digest)
expected = 'b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4'
if digest != expected:
    raise SystemExit('Archive differs from experimental snapshot; inspect version before training.')
