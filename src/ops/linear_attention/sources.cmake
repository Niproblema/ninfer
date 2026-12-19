include("${CMAKE_CURRENT_LIST_DIR}/causal_conv/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kimi_delta_attention/sources.cmake")

add_library(ninfer_delta_product OBJECT "${CMAKE_CURRENT_LIST_DIR}/gated_delta_product.cu")
ninfer_internal_includes(ninfer_delta_product)
ninfer_cuda_non_rdc_archive(ninfer_delta_product)
target_link_libraries(ninfer_delta_product PRIVATE ninfer_core)
target_link_libraries(ninfer_ops PRIVATE ninfer_delta_product)
