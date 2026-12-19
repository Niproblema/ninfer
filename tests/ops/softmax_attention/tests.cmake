ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_softmax_attention_test
  PROCESSORS 2 COST 80
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/device_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/oracle.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/runner.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/cases.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/context.cpp"
  LIBRARIES ninfer_ops
  FORMATS bf16 int8 fp8 nvfp4 k8v4)

include("${CMAKE_CURRENT_LIST_DIR}/qsa/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kpool_mla/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/relative/tests.cmake")

add_executable(ninfer_sparse_mqa_test "${CMAKE_CURRENT_LIST_DIR}/sparse_mqa.cpp")
ninfer_test_includes(ninfer_sparse_mqa_test)
ninfer_op_oracle_options(ninfer_sparse_mqa_test)
target_link_libraries(ninfer_sparse_mqa_test PRIVATE ninfer_sparse_mqa ninfer_core ninfer_op_test_support)
foreach(case IN ITEMS planning short decode boundary)
  add_test(NAME ninfer_sparse_mqa_${case} COMMAND ninfer_sparse_mqa_test --case sparse/${case})
  ninfer_set_op_test_properties(ninfer_sparse_mqa_${case} 1 "")
endforeach()
