# Source in the project directory after creating .venv.
. .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1
export BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p work .tmp
export TMPDIR="$PWD/.tmp"
