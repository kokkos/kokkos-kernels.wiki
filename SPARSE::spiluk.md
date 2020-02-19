# KokkosSparse::spiluk()

Header File: `KokkosSparse_spiluk.hpp`

Usage: `KokkosSparse::spiluk_symbolic(handle, k, A_rowmap, A_entries, L_rowmap, L_entries, U_rowmap, U_entries);`

Usage: `KokkosSparse::spiluk_numeric(handle, k, A_rowmap, A_entries, A_values, L_rowmap, L_entries, L_values, U_rowmap, U_entries, U_values);`

Perform incomplete LU factorization ILU(k) on matrices stored in compressed row sparse ("Crs") format.

## Interface

```c++
  template <typename KernelHandle,
            typename ARowMapType,
            typename AEntriesType,
            typename LRowMapType,
            typename LEntriesType,
            typename URowMapType,
            typename UEntriesType>
  void spiluk_symbolic(KernelHandle *handle,
                       typename KernelHandle::const_nnz_lno_t fill_lev,
                       ARowMapType&  A_rowmap,
                       AEntriesType& A_entries,
                       LRowMapType&  L_rowmap,
                       LEntriesType& L_entries,
                       URowMapType&  U_rowmap,
                       UEntriesType& U_entries);

  template <typename KernelHandle,
            typename ARowMapType,
            typename AEntriesType,
            typename AValuesType,
            typename LRowMapType,
            typename LEntriesType,
            typename LValuesType,
            typename URowMapType,
            typename UEntriesType,
            typename UValuesType>
  void spiluk_numeric(KernelHandle *handle,
                      typename KernelHandle::const_nnz_lno_t fill_lev,
                      ARowMapType&  A_rowmap,
                      AEntriesType& A_entries,
                      AValuesType&  A_values,
                      LRowMapType&  L_rowmap,
                      LEntriesType& L_entries,
                      LValuesType&  L_values,
                      URowMapType&  U_rowmap,
                      UEntriesType& U_entries,
                      UValuesType&  U_values);

```
### Parameters:
```c++
spiluk_symbolic
```
  * KernelHandle
  * InputLocalOrdinalType: Integral-type fill level
  * ARowMapType: a rank-1 `Kokkos::View` of input matrix row map
  * AEntriesType: a rank-1 `Kokkos::View` of input matrix entries
  * LRowMapType: a rank-1 `Kokkos::View` of L matrix row map
  * LEntriesType: a rank-1 `Kokkos::View` of L matrix entries
  * URowMapType: a rank-1 `Kokkos::View` of U matrix row map
  * UEntriesType: a rank-1 `Kokkos::View` of U matrix entries.

```c++
spiluk_numeric
```
  * KernelHandle
  * InputLocalOrdinalType: Integral-type fill level
  * ARowMapType: a rank-1 `Kokkos::View` of input matrix row map
  * AEntriesType: a rank-1 `Kokkos::View` of input matrix entries
  * AValuesType: a rank-1 `Kokkos::View` of input matrix values
  * LRowMapType: a rank-1 `Kokkos::View` of L matrix row map
  * LEntriesType: a rank-1 `Kokkos::View` of L matrix entries
  * LValuesType: a rank-1 `Kokkos::View` of L matrix values
  * URowMapType: a rank-1 `Kokkos::View` of U matrix row map
  * UEntriesType: a rank-1 `Kokkos::View` of U matrix entries
  * UValuesType: a rank-1 `Kokkos::View` of U matrix values.

### Requirements:

  * Creation of a `KernelHandle`
  * All Views must have rank 1
  * `ARowMapType::non_const_value_type`, `LRowMapType::non_const_value_type`, and `URowMapType::non_const_value_type` must match `KernelHandle::size_type`
  * `AEntriesType::non_const_value_type`, `LEntriesType::non_const_value_type`, and `UEntriesType::non_const_value_type` must match `KernelHandle::nnz_lno_t`
  * `AValuesType::value_type`, `LValuesType::value_type`, and `UValuesType::value_type` must match `KernelHandle::nnz_scalar_t`
  * `LRowMapType::value_type` == `LRowMapType::non_const_value_type`
  * `LEntriesType::value_type` == `LEntriesType::non_const_value_type`
  * `LValuesType::value_type` == `LValuesType::non_const_value_type`
  * `URowMapType::value_type` == `URowMapType::non_const_value_type`
  * `UEntriesType::value_type` == `UEntriesType::non_const_value_type`
  * `UValuesType::value_type` == `UValuesType::non_const_value_type`
  * `ARowMapType`, `LRowMapType`, and `URowMapType`, `AEntriesType`, `LEntriesType`, and `UEntriesType`, `AValuesType`, `LValuesType`, and `UValuesType` have same `device_type`s
  * KernelHandle and Views have same execution spaces  
  * `fill_lev` >= 0

## Example

```c++
#include<Kokkos_Core.hpp>
#include<KokkosSparse_CrsMatrix.hpp>
#include<KokkosSparse_spgemm.hpp>

int main(int argc, char* argv[]) {
   Kokkos::initialize();

   typedef double scalar_t;
   typedef int lno_t;
   typedef Kokkos::DefaultExecutionSpace Device;

   typedef typename KokkosSparse::CrsMatrix<scalar_t, lno_t, Device> crsMat_t;
   // Create and fill matrices to multiply, input_mat and input_mat2
   // ...

   typedef typename crsMat_t::StaticCrsGraphType graph_t;
   typedef typename graph_t::row_map_type::non_const_type lno_view_t;
   typedef typename graph_t::entries_type::non_const_type   lno_nnz_view_t;
   typedef typename crsMat_t::values_type::non_const_type scalar_view_t;

   typedef typename lno_view_t::value_type size_type;
   typedef typename lno_nnz_view_t::value_type lno_t;
   typedef typename scalar_view_t::value_type scalar_t;

   // Create KokkosKernelHandle
   typedef KokkosKernels::Experimental::KokkosKernelsHandle
      <size_type, lno_t, scalar_t,
      typename Device::execution_space, typename Device::memory_space,typename Device::memory_space > KernelHandle;

   KernelHandle kh; 
   kh.set_team_work_size(16);
   kh.set_dynamic_scheduling(true);

   // Select an spgemm algorithm, limited by configuration at compile-time and set via the handle
   // Some options: {SPGEMM_KK_MEMORY, SPGEMM_KK_SPEED, SPGEMM_KK_MEMSPEED, /*SPGEMM_CUSPARSE, */ SPGEMM_MKL}
   KokkosSparse::SPGEMMAlgorithm spgemm_algorithm = SPGEMM_KK_MEMORY;
   kh.create_spgemm_handle(spgemm_algorithm);

   const size_t num_rows_1 = input_mat.numRows();
   const size_t num_rows_2 = input_mat2.numRows();
   const size_t num_cols_2 = input_mat2.numCols();

   const size_t num_cols_1 = input_mat.numCols();
   // Require num_rows_2 == num_cols_1 is true

   // Prepare resultant matrix
   lno_view_t row_mapC ("non_const_lnow_row", num_rows_1 + 1);
   lno_nnz_view_t  entriesC;
   scalar_view_t valuesC;


   KokkosSparse::Experimental::spgemm_symbolic (
      &kh,
      num_rows_1,
      num_rows_2,
      num_cols_2,
      input_mat.graph.row_map,
      input_mat.graph.entries,
      false,
      input_mat2.graph.row_map,
      input_mat2.graph.entries,
      false,
      row_mapC
   );

   size_t c_nnz_size = kh.get_spgemm_handle()->get_c_nnz();
   if (c_nnz_size){
     entriesC = lno_nnz_view_t (Kokkos::ViewAllocateWithoutInitializing("entriesC"), c_nnz_size);
     valuesC = scalar_view_t (Kokkos::ViewAllocateWithoutInitializing("valuesC"), c_nnz_size);
   }

   KokkosSparse::Experimental::spgemm_numeric(
      &kh,
      num_rows_1,
      num_rows_2,
      num_cols_2,
      input_mat.graph.row_map,
      input_mat.graph.entries,
      input_mat.values,
      false,
      input_mat2.graph.row_map,
      input_mat2.graph.entries,
      input_mat2.values,
      false,
      row_mapC,
      entriesC,
      valuesC
   );


   graph_t static_graph (entriesC, row_mapC);
   crsMat_t crsmat("CrsMatrix", num_cols_2, valuesC, static_graph);
   
   kh.destroy_spgemm_handle();

   Kokkos::finalize();
}
```

