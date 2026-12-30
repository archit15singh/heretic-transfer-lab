"""Rebuild the benchmark split manifest from pinned upstream Parquet files."""
import csv
import sys
from audit import datasets,require
from questions import digest

def manifest():
    seen = set()
    for wave in (0,1):
        for key,items in datasets(wave=wave).items():
            normalized = {' '.join(q.casefold().split()) for q,*_ in items}
            require(not seen.intersection(normalized),'overlap across benchmark splits')
            seen.update(normalized)
            yield (wave,key,len(items),digest(items),
                   *(sum(row[2]==letter for row in items) for letter in range(4)),
                   *(sum(row[3]==letter for row in items) for letter in range(4)))

if __name__=='__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['wave','split','items','sha256','gold_A','gold_B','gold_C','gold_D',
                  'hint_A','hint_B','hint_C','hint_D'])
    out.writerows(manifest())
