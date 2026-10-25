"""Arrange the existing ranked RF export in two blocks; keep every entry."""
from pathlib import Path

base = Path(__file__).resolve().parent
entries = []
for line in (base / 'RF_importance.tex').read_text(encoding='utf-8').splitlines():
    if '&' not in line:
        continue
    name, value = line.removesuffix(r'\\').split('&')
    try:
        float(value.strip())
    except ValueError:
        continue
    entries.append((name.strip(), value.strip()))

half = (len(entries) + 1) // 2
rows = [r'\begin{tabular}{@{}rlr@{\hspace{1.5em}}rlr@{}}', r'\toprule',
        r'Rank & Feature & Importance & Rank & Feature & Importance \\',
        r'\midrule']
for i in range(half):
    left = f'{i+1} & {entries[i][0]} & {entries[i][1]}'
    j = i + half
    right = f'{j+1} & {entries[j][0]} & {entries[j][1]}' if j < len(entries) else ' & & '
    rows.append(left + ' & ' + right + r' \\')
rows += [r'\bottomrule', r'\end{tabular}']
(base / 'RF_importance_compact.tex').write_text('\n'.join(rows)+'\n', encoding='utf-8')
