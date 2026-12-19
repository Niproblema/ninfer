target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/combine_mix.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/norm_combine.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/stream_mean.cu")
include("${CMAKE_CURRENT_LIST_DIR}/mix/sources.cmake")

if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/norm_combine/rtx5090/dispatch.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm_combine/rtx5090/shapes/h2048.cu"
    "${CMAKE_CURRENT_LIST_DIR}/norm_combine/rtx5090/shapes/h2560.cu"
    "${CMAKE_CURRENT_LIST_DIR}/norm_combine/rtx5090/shapes/h5120.cu")
else()
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/norm_combine/${NINFER_TARGET}/launch.cu")
endif()

add_library(ninfer_wide_residual OBJECT "${CMAKE_CURRENT_LIST_DIR}/wide.cu")
ninfer_internal_includes(ninfer_wide_residual)
ninfer_cuda_non_rdc_archive(ninfer_wide_residual)
target_link_libraries(ninfer_wide_residual PRIVATE ninfer_core)
target_link_libraries(ninfer_ops PRIVATE ninfer_wide_residual)
