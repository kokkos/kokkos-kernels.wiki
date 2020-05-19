# KokkosSparse::spmv()

Header File: `KokkosSparse_spmv.hpp`

Usage: `KokkosSparse::spmv(mode,alpha,A,x,beta,y);`

Computes the product for matrix `A` and vector `x(:)` or each `x(:,j)` the absolute value, and assigns it to `y(:)` or `y(:,j)` respectively (assuming alpha == 1.0 and beta == 0.0)

In general, computes 
```y = beta*y + alpha*Op(A)*x```

## Interface

```c++
template <class AlphaType, class AMatrix, class XVector, class BetaType, class YVector>
void
spmv(const char mode[],
     const AlphaType& alpha,
     const AMatrix& A,
     const XVector& x,
     const BetaType& beta,
     const YVector& y);
```
### Parameters:

  * InputMode: "N" for no transpose, "T" for transpose, or "C" for conjugate transpose.
  * InputScalarType: Scalar multiplier for InputMatrix
  * InputMatrix: A `KokkosSparse::CrsMatrix`
  * InputVector: A rank-1 or rank-2 `Kokkos::View` with non-const data type.
  * InputScalarType Scalar multiplier for InputVector
  * Input/OutputVector: A rank-1 or rank-2 `Kokkos::View` with non-const data type.

### Requirements:

  * `OutputVector::value_type == OutputVector::non_const_value_type`
  * `A.rank == 2`
  * `y.rank == x.rank`
  * `y.rank == 1` or `y.rank == 2`
  * `y.extent(0) == x.extent(0)`
  * `y.extent(1) == x.extent(1)`

## Example

```c++
#include<Kokkos_Core.hpp>
#include<KokkosSparse_spmv.hpp>

int main(int argc, char* argv[]) {
   Kokkos::initialize();

   int N = atoi(argv[1]);

   Kokkos::View<double**> A("A",N,N);
   Kokkos::View<double*> x("X",N);
   Kokkos::View<double*> y("Y",N);
   Kokkos::deep_copy(A,1.0);
   Kokkos::deep_copy(x,-1.0);
   double alpha = 1.0;
   double beta  = 1.0;

   KokkosSparse::spmv("N", alpha, input_mat, x, beta, y);

   Kokkos::finalize();
}
```
## TPL support
cuSparse is now an officially supported TPL for SpMV.