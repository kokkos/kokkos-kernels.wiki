# KokkosBlas::iamax()

Header File: `KokkosBlas1_iamax.hpp`

Usage: `nrm = KokkosBlas::iamax(x);`
       `KokkosBlas::iamax(r,x);`

Return the (smallest) index of the element of the maximum magnitude of `x`. 

## Interface Single Vector Only

```c++
template<class VectorX, class VectorY>
InnerProductSpaceTraits<VectorX::non_const_value_type>::mag_type
nrm_inf (const VectorX& X);
```
### Parameters:

  * VectorX: A rank-1 `Kokkos::View`

### Requirements:

  * `X.rank == 1`

## Interface Single and MultiVector

```c++
template<class ReturnVector, class VectorX>
void nrm_inf (const ReturnVector& R, const VectorX& X);
```
### Parameters:
  
  * ReturnVector: A rank-0 or rank-1 `Kokkos::View`
  * VectorX: A rank-1 or rank-2 `Kokkos::View`

### Requirements:

  * `X.rank == R.rank + 1`
  * `R.extent(0) == X.extent(1)`
  * `ReturnVector::non_const_value_type == ReturnVector::value_type`

## Example

```c++
#include<Kokkos_Core.hpp>
#include<KokkosBlas1_nrm_inf.hpp>

int main(int argc, char* argv[]) {
   Kokkos::initialize();

   int N = atoi(argv[1]);

   Kokkos::View<double*> x("X",N);
   Kokkos::deep_copy(x,3.0);
   Kokkos::View<double> x_5(x,5);
   Kokkos::deep_copy(x,-7.5);

   double x_nrm = KokkosBlas::nrm_inf(x);

   printf("X_nrm: %lf Expected: %lf Diff: %e\n",x_nrm,7.5,x_nrm-7.5);

   Kokkos::finalize();
}
```

