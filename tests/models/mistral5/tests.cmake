ninfer_add_test(ninfer_mistral5_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/state.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/registry.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/state.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/mistral5/workspace.cpp"
  LIBRARIES ninfer_core ninfer_artifact ninfer_sparse_mqa ninfer::json)

add_executable(ninfer_mistral5_bindings_test "${CMAKE_CURRENT_LIST_DIR}/bindings.cpp")
ninfer_test_includes(ninfer_mistral5_bindings_test)
target_link_libraries(ninfer_mistral5_bindings_test PRIVATE ninfer_model_execution)

ninfer_add_op_test(ninfer_mistral5_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/attention.cpp"
  LIBRARIES ninfer_model_execution)

# Keep the first device check independent of the full model execution library.
add_custom_target(ninfer_mistral5_gpu_check
  COMMAND $<TARGET_FILE:ninfer_mistral5_state_test>
  COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_LIST_DIR}/check_gpu.cmake"
          $<TARGET_FILE:ninfer_delta_product_test>
          $<TARGET_FILE:ninfer_sparse_mqa_test>
          $<TARGET_FILE:ninfer_wide_residual_test>
          $<TARGET_FILE:ninfer_clamped_relu2_test>
          $<TARGET_FILE:ninfer_latent_moe_test>
          $<TARGET_FILE:ninfer_routed_relu2_test>
  USES_TERMINAL VERBATIM)

# Also exercise projection dispatch, cache transitions and graph decode.
add_custom_target(ninfer_mistral5_attention_check
  COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_LIST_DIR}/check_gpu.cmake"
          $<TARGET_FILE:ninfer_mistral5_attention_test>
  DEPENDS ninfer_mistral5_gpu_check
  USES_TERMINAL VERBATIM)

ninfer_add_op_test(ninfer_mistral5_text_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/text.cpp"
  LIBRARIES ninfer_model_execution)

add_custom_target(ninfer_mistral5_text_check
  COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_LIST_DIR}/check_gpu.cmake"
          $<TARGET_FILE:ninfer_mistral5_text_test>
  DEPENDS ninfer_mistral5_attention_check
  USES_TERMINAL VERBATIM)

# Optional real-weight validation of a converted artifact, outside the Engine.
add_executable(ninfer_mistral5_probe "${CMAKE_CURRENT_LIST_DIR}/probe.cpp")
ninfer_test_includes(ninfer_mistral5_probe)
target_link_libraries(ninfer_mistral5_probe PRIVATE ninfer_model_execution)

ninfer_add_test(ninfer_mistral5_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/session.cpp"
  LIBRARIES ninfer_model_control)

# Explicit artifact path required. Keep model weights out of the default test suite.
if(TARGET ninfer_engine)
  add_executable(ninfer_mistral5_engine_test "${CMAKE_CURRENT_LIST_DIR}/engine.cpp")
  target_link_libraries(ninfer_mistral5_engine_test PRIVATE ninfer::engine)
endif()
