ninfer_add_test(ninfer_mistral5_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/state.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/state.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/workspace.cpp"
  LIBRARIES ninfer_core ninfer_artifact ninfer_sparse_mqa ninfer::json)

add_executable(ninfer_mistral5_bindings_test
  "${CMAKE_CURRENT_LIST_DIR}/bindings.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/config.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/bindings.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/mistral5/weights.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/common/weights.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/common/bindings.cpp")
ninfer_test_includes(ninfer_mistral5_bindings_test)
target_link_libraries(ninfer_mistral5_bindings_test PRIVATE ninfer_core ninfer_artifact ninfer::json)

ninfer_add_op_test(ninfer_mistral5_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/attention.cpp"
  LIBRARIES ninfer_model_execution)
