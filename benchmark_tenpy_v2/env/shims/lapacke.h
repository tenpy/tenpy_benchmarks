/* env/shims/lapacke.h -- LAPACKE header shim for the MKL-only benchmark env (written 2026-12-01 UTC).
 *
 * lasyten's CMake does find_path(LASYTEN_LAPACKE_INCLUDE_DIR lapacke.h ...) and eigen.cpp includes <lapacke.h>. In an env with
 * libblas/liblapack = *_mkl the conda-forge packages (liblapacke, mkl-devel) ship NO lapacke.h; only mkl-include's mkl_lapacke.h
 * (same LAPACKE API, symbols come from MKL). Adding libopenblas just for the header would make CMake's FindBLAS pick OpenBLAS
 * (it is tried before Intel MKL) and break GUIDE R11. So build with
 *     -C cmake.define.LASYTEN_LAPACKE_INCLUDE_DIR=<repo>/env/shims
 * (env/lasyten_smoke_build.sh does this). lasyten defines LAPACK_COMPLEX_CUSTOM and the lapack_complex_* macros before the include;
 * mkl_lapacke.h honours them.
 */
#include <mkl_lapacke.h>
