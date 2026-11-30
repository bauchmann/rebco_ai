set -e
python bench_2d_kernel.py engine=python lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py engine=compiled lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py engine=compiled lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py engine=python lines=5 ne=40 T=100 pc=hlu
