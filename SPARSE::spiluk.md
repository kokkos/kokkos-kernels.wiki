# KokkosSparse::spiluk()

Header File: `KokkosSparse_spiluk.hpp`

Usage: `KokkosSparse::spiluk_symbolic(handle, k, A_rowmap, A_entries, L_rowmap, L_entries, U_rowmap, U_entries);`

Usage: `KokkosSparse::spiluk_numeric(handle, k, A_rowmap, A_entries, A_values, L_rowmap, L_entries, L_values, U_rowmap, U_entries, U_values);`

Perform incomplete LU factorization ILU(k).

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
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputMatrixRowMap: A rank-1 `Kokkos::View`
  * InputMatrixEntries: A rank-1 `Kokkos::View`
  * InputModeBool: Currently must be "false" (transpose not yet implemented)
  * InputMatrixRowMap: A rank-1 `Kokkos::View`
  * InputMatrixEntries: A rank-1 `Kokkos::View`
  * InputModeBool: Currently must be "false" (transpose not yet implemented)
  * Input/OutputRowMap: A rank-1 `Kokkos::View` with non-const data type.
  * Input/OutputEntries: A rank-1 `Kokkos::View` with non-const data type.
  * Input/OutputValues: A rank-1 `Kokkos::View` with non-const data type.

```c++
spiluk_numeric
```
  * KernelHandle
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputLocalOrdinalType: Integral-type size for matrix dimension
  * InputMatrixRowMap: A rank-1 `Kokkos::View`
  * InputMatrixEntries: A rank-1 `Kokkos::View`
  * InputMatrixValues: A rank-1 `Kokkos::View`
  * InputModeBool: Currently must be "false" (transpose not yet implemented)
  * InputMatrixRowMap: A rank-1 `Kokkos::View`
  * InputMatrixEntries: A rank-1 `Kokkos::View`
  * InputMatrixValues: A rank-1 `Kokkos::View`
  * InputModeBool: Currently must be "false" (transpose not yet implemented)
  * Input/OutputRowMap: A rank-1 `Kokkos::View` with non-const data type.
  * Input/OutputEntries: A rank-1 `Kokkos::View` with non-const data type.
  * Input/OutputValues: A rank-1 `Kokkos::View` with non-const data type.

### Requirements:

  * Creation of a `KernelHandle`
  * `Matrix::value_type == Matrix::non_const_value_type`
  * `trasposeA==false && transposeB==false` (transpose is not yet implemented)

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

