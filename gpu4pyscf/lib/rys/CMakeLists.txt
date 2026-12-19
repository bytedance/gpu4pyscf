add_library(rys SHARED rys_roots.cu boys.cu)
set_target_properties(rys PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})
gpu4pyscf_configure_gpu_target(rys)
# Keep the separate multiply/add rounding of the original Boys coefficients.
set_source_files_properties(boys.cu PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
