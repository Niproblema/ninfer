target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/linear_scores.cpp")

if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/rtx5090/n262144_k3072.cu")
endif()
