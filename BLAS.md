# Overview
The intended use-case for `KokkosBlas` functions is for operating on a single set of vectors. For operating on multiple sets of vectors, see the [[KokkosBatched|Batched-BLAS-and-LAPACK]] BLAS and LAPACK functions. There are nine BLAS-1 functions listed [[below|BLAS#functions-with-an-overload-that-calls-kokkosfence]] which call `Kokkos::fence` internally; all other `KokkosBlas` functions do not call `Kokkos::fence`. If the caller specifies the result vector type as a template argument, the caller is responsible for determining when to `Kokkos::fence`.

# BLAS 1 Kernels

Functions in this category are the equivalent of standard BLAS-1 type functions. In addition to taking `Kokkos::View` instead of raw pointers, these functions are also able to operate on multi-vectors, that is 2D-objects, where the second dimension is treated as a vector id, and the 1D BLAS operations are applied to each vector respectively. 

## Top Level Functions:
Functions which use a full execution space instance:
* [[abs|BLAS-1::abs]] Element wise absolute value. `y[i] = |x[i]|`
* [[axpy|BLAS-1::axpy]] Vector addition `y[i] = y[i] + alpha * x[i]`
* [[axpby|BLAS-1::axpby]] Vector addition `y[i] = beta * y[i] + alpha * x[i]`
* [[fill|BLAS-1::fill]] Setting each element of a vector. `x[i] = alpha`
* [[dot|BLAS-1::dot#interface-single-and-multivector]] Inner product. `delta = SUM_i(y[i] * x[i])`
* [[mult|BLAS-1::mult]] Elememt wise multiplication of two vectors `y[i] = beta * y[i] + alpha * a[i] * x[i]`
* [[iamax|BLAS-1::iamax#single-and-multivector-interface]] Finding index of element having max. absolute value of a vector. `ARGMAX_i( |x[i]| )`
* [[reciprocal|BLAS-1::reciprocal]] Element wise reciprocal of a vector. `y[i] = 1/x[i]`
* [[scal|BLAS-1::scal]] Element wise multiplication of a vector with a scalar. `y[i] = alpha * x[i]`
* [[nrm1|BLAS-1::nrm1#interface-single-and-multivector]] 1-Norm of a vector. `nrm1 = SUM_i( |x[i]| )`
* [[nrm2|BLAS-1::nrm2#interface-single-and-multivector]] 2-Norm of a vector. `nrm2 = SQRT(SUM_i( |x[i]| * |x[i]| ))`
* [[nrm2_squared|BLAS-1::nrm2_squared#interface-single-and-multivector]] Square of a 2-Norm of a vector. `nrm2 = SUM_i( |x[i]| * |x[i]| )`
* [[nrm2w|BLAS-1::nrm2w#interface-single-and-multivector]] Weighted 2-Norm of a vector. 
  `nrm2 = SQRT(SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| ))`
* [[nrm2w_squared|BLAS-1::nrm2w_squared#interface-single-and-multivector]] Square of a weighted 2-Norm of a vector. 
  `nrm2 = SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| )`
* [[nrminf|BLAS-1::nrminf#interface-single-and-multivector]] Inf-Norm of a vector. `nrminf = MAX_i( |x[i]| )`
* [[update|BLAS-1::update]] Vector addition `z[i] = gamma * z[i] + alpha * x[i] + beta * y[i]`
* [[sum|BLAS-1::sum#single-and-multivector-interface]] Sum of all elements in a vector. `sum = SUM_i( x[i] )`

### Functions with an overload that calls Kokkos::fence
The following BLAS-1 functions provide a single vector interface that calls `Kokkos::fence` internally due to the result vector residing on the host. For details about which execution space `Kokkos::fence` is called on, see the link to each functions' documentation. Use any overload which accepts a result vector type as a template argument to avoid `Kokkos::fence` being called within these BLAS-1 functions.
* [[dot|BLAS-1::dot#interface-single-vector-only]] Inner product. `delta = SUM_i(y[i] * x[i])`
* [[iamax|BLAS-1::iamax#single-vector-interface]] Finding index of element having max. absolute value of a vector. `ARGMAX_i( |x[i]| )`
* [[nrm1|BLAS-1::nrm1#interface-single-vector-only]] 1-Norm of a vector. `nrm1 = SUM_i( |x[i]| )`
* [[nrm2|BLAS-1::nrm2#interface-single-vector-only]] 2-Norm of a vector. `nrm2 = SQRT(SUM_i( |x[i]| * |x[i]| ))`
* [[nrm2_squared|BLAS-1::nrm2_squared#interface-single-vector-only]] Square of a 2-Norm of a vector. `nrm2 = SUM_i( |x[i]| * |x[i]| )`
* [[nrm2w|BLAS-1::nrm2w#interface-single-vector-only]] Weighted 2-Norm of a vector. 
  `nrm2 = SQRT(SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| ))`
* [[nrm2w_squared|BLAS-1::nrm2w_squared#interface-single-vector-only]] Square of a weighted 2-Norm of a vector. 
  `nrm2 = SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| )`
* [[nrminf|BLAS-1::nrminf#interface-single-vector-only]] Inf-Norm of a vector. `nrminf = MAX_i( |x[i]| )`
* [[sum|BLAS-1::sum#single-vector-interface]] Sum of all elements in a vector. `sum = SUM_i( x[i] )`

## Team Level Functions:
Functions which use a full execution space instance:
 
* [[abs|BLAS-1::team-abs]] Element wise absolute value. `y[i] = |x[i]|`
* [[axpy|BLAS-1::team-axpy]] Vector addition `y[i] = y[i] + alpha * x[i]`
* [[axpby|BLAS-1::team-axpby]] Vector addition `y[i] = beta * y[i] + alpha * x[i]`
* [[dot|BLAS-1::team-dot]] Inner product. `delta = SUM_i(y[i] * x[i])`
* [[fill|BLAS-1::team-fill]] Setting each element of a vector. `x[i] = alpha`
* [[mult|BLAS-1::team-mult]] Elememt wise multiplication of two vectors `y[i] = beta * y[i] + alpha * a[i] * x[i]`
* [[nrm1|BLAS-1::team-nrm1]] 1-Norm of a vector. `nrm1 = SUM_i( |x[i]| )`
* [[nrm2|BLAS-1::team-nrm2]] 2-Norm of a vector. `nrm2 = SQRT(SUM_i( |x[i]| * |x[i]| ))`
* [[nrm2_squared|BLAS-1::team-nrm2_squared]] Square of a 2-Norm of a vector. `nrm2 = SUM_i( |x[i]| * |x[i]| )`
* [[nrm2w|BLAS-1::team-nrm2w]] Weighted 2-Norm of a vector. 
  `nrm2 = SQRT(SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| ))`
* [[nrm2w_squared|BLAS-1::team-nrm2w_squared]] Square of a weighted 2-Norm of a vector. 
  `nrm2 = SUM_i( |x[i]| / |w[i]| * |x[i]| / |w[i]| )`
* [[nrminf|BLAS-1::team-nrminf]] Inf-Norm of a vector. `nrminf = MAX_i( |x[i]| )`
* [[reciprocal|BLAS-1::team-reciprocal]] Element wise reciprocal of a vector. `y[i] = 1/x[i]`
* [[scal|BLAS-1::team-scal]] Element wise multiplication of a vector with a scalar. `y[i] = alpha * x[i]`
* [[sum|BLAS-1::team-sum]] Sum of all elements in a vector. `sum = SUM_i( x[i] )`
* [[update|BLAS-1::team-update]] Vector addition `z[i] = gamma * z[i] + alpha * x[i] + beta * y[i]`

# BLAS 2 Kernels

Functions in this category are the equivalent of standard BLAS-2 type functions.

## Functions: 
* [[gemv|BLAS-2::gemv]] Matrix Vector Multiplication `y[i] = beta * y[i] + alpha * SUM_j(A[i,j] * x[j])`


# BLAS 3 Kernels

Functions in this category are the equivalent of standard BLAS-3 type functions.

## Functions: 
* [[gemm|BLAS-3::gemm]] Matrix Matrix Multiplication `C[i,j] = gamma * C[i,j] + alpha * SUM_k(A[i,k] * B[k,j])`
* [[trsm|BLAS-3::trsm]] Triangular linear system solve with multiple right-hand-sides `op(A)*X = alpha*B` or `X*op(A) = alpha*B`
* [[trmm|BLAS-3::trmm]] Triangular matrix multiply `B = alpha*B*op(A)` or `B = alpha*op(A)*B`


# TPL Support for BLAS functions using cuBLAS

KokkosKernels allows calling cuBLAS functions through KokkosKernels interfaces. The current supported functions are:
* [[axpy|BLAS-1::axpy]] Vector addition `y = y + alpha * x`
* [[axpby|BLAS-1::axpby]] Vector addition `y = beta * y + alpha * x`
  * Equivalent cuBLAS functions: `cublasSaxpy`,`cublasDaxpy`, `cublasCaxpy`, `cublasZaxpy`
* [[dot|BLAS-1::dot]] Inner product.
  * Equivalent cuBLAS functions: `cublasSdot`, `cublasDdot`, `cublasCdotu`, `cublasZdotu`
* [[iamax|BLAS-1::iamax]] Find index of element having max. absolute value of a vector.
  * Equivalent cuBLAS functions: `cublasIsamax`, `cublasIdamax`, `cublasIcamax`, `cublasIzamax`
* [[nrm1|BLAS-1::nrm1]] 1-Norm of a vector.
  * Equivalent cuBLAS functions: `cublasSasum`, `cublasDasum`, `cublasScasum`, `cublasDzasum`
* [[nrm2|BLAS-1::nrm2]] 2-Norm of a vector.
  * Equivalent cuBLAS functions: `cublasSnrm2`, `cublasDnrm2`, `cublasScnrm2`, `cublasDznrm2`
* [[nrm_inf|BLAS-1::nrm_inf]] Inf-Norm of a vector.
  * Equivalent cuBLAS functions: ` cublasIsamax`, `cublasIdamax`,`cublasIcamax`,`cublasIzamax`
* [[scal|BLAS-1::scal]] Element wise multiplication of a vector with a scalar. `y = alpha * x`
  * Equivalent cuBLAS functions: `cublasSscal`, `cublasDscal`, `cublasCscal`, `cublasZscal`
* [[gemv|BLAS-2::gemv]] Matrix Vector Multiplication `y = beta * y + alpha * A * x`
  * Equivalent cuBLAS functions: `cublasSgemv`, `cublasDgemv`, `cublasCgemv`, `cublasZgemv`
* [[gemm|BLAS-3::gemm]] Matrix Matrix Multiplication `C = gamma * C + alpha * A * B`
  * Equivalent cuBLAS functions: `cublasSgemm`, `cublasDgemm`, `cublasCgemm`, `cublasZgemm`
* [[trsm|BLAS-3::trsm]] Triangular solve with multiple right-hand sides `op(A)*X = alpha*B` or `X*op(A) = alpha*B`.
  * Equivalent cuBLAS functions: `cublasStrsm`, `cublasDtrsm`, `cublasCtrsm`, `cublasZtrsm`
* [[trmm|BLAS-3::trmm]] Triangular matrix multiply `B = alpha*B*op(A)` or `B = alpha*op(A)*B`.
  * Equivalent cuBLAS functions: `cublasStrmm`, `cublasDtrmm`, `cublasCtrmm`, `cublasZtrmm`

Usage: Enable the use of TPL cuBLAS by adding `KOKKOSKERNELS_ENABLE_TPLS=cublas` in the Makefile.


# TPL Support for BLAS/LAPACK functions using MAGMA

KokkosKernels allows calling MAGMA functions through KokkosKernels interfaces. The current supported functions are:
* [[gesv|BLAS::gesv]] Linear equation system solve using LU factorization with multiple right-hand sides `A*X = B` (partial pivoting variant and no pivoting variant).
  * Equivalent MAGMA functions: `magma_sgesv_gpu`, `magma_dsgesv_gpu`, `magma_cgesv_gpu`, `magma_zgesv_gpu`, `magma_sgesv_nopiv_gpu`, `magma_dsgesv_nopiv_gpu`, `magma_cgesv_nopiv_gpu`, `magma_zgesv_nopiv_gpu`
* [[trtri|BLAS::trtri]] Triangular matrix inverse.
  * Equivalent MAGMA functions: `magma_strtri_gpu`, `magma_dtrtri_gpu`, `magma_ctrtri_gpu`, `magma_ztrtri_gpu`.

Usage: Enable the use of TPL MAGMA by adding `KOKKOSKERNELS_ENABLE_TPLS=magma` in the Makefile.
