set -e
python bench_hmat_kernel.py N=10000,100000 reps=7 threads=1,4,8
python bench_2d_kernel.py kernel=old threads=1 lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py kernel=new threads=1 lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py kernel=new lines=5 ne=40 T=100 pc=hlu
python bench_2d_kernel.py kernel=old threads=8 lines=5 ne=40 T=100 pc=hlu
