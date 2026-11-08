"""Write one list file per E14 stage. usage: make_lists.py OUT_DIR"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import grid
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for s in 'ABCDFR':
    (out/f'{s}.txt').write_text('\n'.join(grid.stage(s)) + '\n')
    print(s, len(grid.stage(s)))
