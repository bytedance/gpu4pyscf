set(GPU_SRCS
  md_contract_j.cu
  unrolled_md_j_4dm.cu
  md_j_driver.cu
  md_pairdata.c
  contract_int3c2e.cu
  pbc_md_contract_j.cu
  contract_Et.cu
)

set(UNROLLED_SRCS
  unrolled_md_j.cu
  unrolled_md_j_sep.cu
  unrolled_md_j_mixed.cu
  unrolled_int3c2e_md.cu
)

if(USE_SYCL OR USE_HIP)
  list(APPEND GPU_SRCS ${UNROLLED_SRCS})
endif()

if(NOT USE_SYCL)
  list(APPEND GPU_SRCS md_indices.cu)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")
endif()

if(NOT USE_SYCL AND NOT USE_HIP)
  add_library(gvhf_md_unrolled OBJECT ${UNROLLED_SRCS})
  set_target_properties(gvhf_md_unrolled PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF)
  add_library(gvhf_md SHARED ${GPU_SRCS} $<TARGET_OBJECTS:gvhf_md_unrolled>)
else()
  add_library(gvhf_md SHARED ${GPU_SRCS})
endif()

set_target_properties(gvhf_md PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

if(NOT USE_SYCL)
  set_target_properties(gvhf_md PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

target_link_libraries(gvhf_md PRIVATE OpenMP::OpenMP_C)
gpu4pyscf_configure_gpu_target(gvhf_md)
