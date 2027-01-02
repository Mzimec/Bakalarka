cmake_minimum_required(VERSION 3.20)
project(CardsNative LANGUAGES CXX)

add_library(cards_priority SHARED
    api/native_match.cpp
    api/projected_duel.cpp
    api/priority.hpp
    api/policy_value.hpp
    engine/position.cpp
    engine/priority.cpp
    engine/priority_state.hpp
    engine/setup.cpp
    engine/turn.cpp
    rules/card_rules.cpp
    rules/card_rules.hpp
    rules/combat.cpp
    rules/effects.cpp
    rules/semantic_runtime.cpp
    rules/mana.cpp
    rules/replacement.cpp
    ai/information_search.cpp
    ai/combat_transitions.cpp
    ai/cast_scheduler.hpp
    ai/modular_policy.cpp
    ai/search_belief.cpp
    ai/search_policy.cpp
    model/encoder.cpp
    model/encoder.hpp
    model/entity_encoder.cpp
    model/entity_encoder.hpp
    model/policy_value.cpp
)
target_include_directories(cards_priority PUBLIC api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(cards_priority PUBLIC cxx_std_20)
target_compile_definitions(cards_priority PRIVATE CARDS_BUILD_DLL)
option(CARDS_R1_LINKED_CATALOG "Build the staged, experimentally linked semantic catalog (not neural-ready)" OFF)
if(CARDS_R1_LINKED_CATALOG)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/generated/r1_linked_catalog.inc")
        message(FATAL_ERROR "Stage an R1 linked catalog before enabling CARDS_R1_LINKED_CATALOG")
    endif()
    # Export to every consumer of the constexpr card catalog to avoid ODR mismatches.
    target_compile_definitions(cards_priority PUBLIC CARDS_R1_LINKED_CATALOG)
endif()

option(CARDS_P58B_ALLOCATION_DIAGNOSTICS "Attribute board allocations in a separate diagnostic pass" OFF)
if(CARDS_P58B_ALLOCATION_DIAGNOSTICS)
    target_compile_definitions(cards_priority PRIVATE CARDS_P58B_ALLOCATION_DIAGNOSTICS)
endif()
option(CARDS_P57_PROFILE "Enable the frozen Frontier benchmark probe" OFF)
if(CARDS_P57_PROFILE)
    target_compile_definitions(cards_priority PRIVATE CARDS_P57_PROFILE)
    target_sources(cards_priority PRIVATE ai/frontier_allocations.cpp)
endif()
if(MSVC)
    target_compile_options(cards_priority PRIVATE /W4 /permissive-)
else()
    target_compile_options(cards_priority PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Opt-in local CPU optimization. Only the inference translation unit requires
# AVX2. Do not distribute this binary to machines without AVX2 support.
option(CARDS_INFERENCE_AVX2 "Use AVX2 double-precision inference lanes" OFF)
if(CARDS_INFERENCE_AVX2)
    set_property(SOURCE model/policy_value.cpp APPEND PROPERTY COMPILE_DEFINITIONS CARDS_INFERENCE_AVX2)
    if(MSVC)
        set_property(SOURCE model/policy_value.cpp APPEND PROPERTY COMPILE_OPTIONS /arch:AVX2 /fp:strict)
    else()
        set_property(SOURCE model/policy_value.cpp APPEND PROPERTY COMPILE_OPTIONS -mavx2 -ffp-contract=off)
    endif()
endif()

# Explicit opt-in for real self-play/training binaries. Non-H32 or non-schema-5
# models keep their original arithmetic. The reference build always defaults to 0.
set(CARDS_INFERENCE_MIXED_MODE "0" CACHE STRING "Default H32 mixed projection mode (0, 1, 2)")
set_property(CACHE CARDS_INFERENCE_MIXED_MODE PROPERTY STRINGS 0 1 2)
if(NOT CARDS_INFERENCE_MIXED_MODE MATCHES "^[012]$")
    message(FATAL_ERROR "CARDS_INFERENCE_MIXED_MODE must be 0, 1 or 2")
endif()
if(NOT CARDS_INFERENCE_MIXED_MODE STREQUAL "0" AND NOT CARDS_INFERENCE_AVX2)
    message(FATAL_ERROR "Mixed H32 projections require CARDS_INFERENCE_AVX2")
endif()
target_compile_definitions(cards_priority PRIVATE CARDS_INFERENCE_MIXED_MODE=${CARDS_INFERENCE_MIXED_MODE})
# Opt-in exact inference reuse for every schema-5 model loaded by training or arena.
option(CARDS_INFERENCE_REUSE "Enable exact P41/P42 inference caches by default" OFF)
if(CARDS_INFERENCE_REUSE)
    set(CARDS_INFERENCE_REUSE_LEVEL "2" CACHE STRING "Default reuse: 1 projection, 2 projection + features")
    set_property(CACHE CARDS_INFERENCE_REUSE_LEVEL PROPERTY STRINGS 1 2)
    if(NOT CARDS_INFERENCE_REUSE_LEVEL MATCHES "^[12]$")
        message(FATAL_ERROR "CARDS_INFERENCE_REUSE_LEVEL must be 1 or 2")
    endif()
    target_compile_definitions(cards_priority PRIVATE CARDS_INFERENCE_REUSE=${CARDS_INFERENCE_REUSE_LEVEL})
endif()


add_library(cards_console STATIC cli/console.cpp cli/console_view.cpp cli/console.hpp)
target_include_directories(cards_console PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_console PUBLIC cards_priority)

add_executable(cards_native cli/main.cpp cli/deck_list.cpp cli/deck_list.hpp cli/external_match.cpp)
target_include_directories(cards_native PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_native PRIVATE cards_console)

include(CTest)
if(BUILD_TESTING)
    # Isolated typed continuation storage tests; no catalog or DLL linkage.
    add_executable(cards_typed_result_frame_test checks/typed_result_frame_test.cpp)
    target_compile_features(cards_typed_result_frame_test PRIVATE cxx_std_20)
    add_test(NAME cards_typed_result_frame_test COMMAND cards_typed_result_frame_test)
    add_executable(cards_exact_inference_input_test checks/exact_inference_input_test.cpp)
    target_compile_features(cards_exact_inference_input_test PRIVATE cxx_std_20)
    add_test(NAME cards_exact_inference_input_test COMMAND cards_exact_inference_input_test)
    add_executable(cards_priority_test checks/priority_test.cpp)
    target_link_libraries(cards_priority_test PRIVATE cards_priority)
    if(CARDS_P57_PROFILE)
        target_compile_definitions(cards_priority_test PRIVATE CARDS_P57_PROFILE)
    endif()
    # Native regression fixtures keep several large PositionImage snapshots on
    # the stack. MSVC's default 1 MiB reserve is insufficient for these tests.
    if(MSVC)
        target_link_options(cards_priority_test PRIVATE /STACK:33554432)
    endif()
    add_test(NAME cards_priority_test COMMAND cards_priority_test)
    # Compile an internal regression hook only in test builds, so the existing
    # DLL and model interfaces need no changes and the core compiles only once.
    target_sources(cards_priority PRIVATE checks/group_filter_test.cpp)
    add_executable(cards_group_filter_test checks/group_filter_test_main.cpp)
    target_link_libraries(cards_group_filter_test PRIVATE cards_priority)
    add_test(NAME cards_group_filter_test COMMAND cards_group_filter_test)
    add_test(NAME cards_native_demo COMMAND cards_native --auto)
    add_executable(cards_console_test checks/console_test.cpp)
    target_link_libraries(cards_console_test PRIVATE cards_console)
    add_test(NAME cards_console_test COMMAND cards_console_test)
    add_executable(cards_tactical_benchmark checks/tactical_benchmark.cpp cli/deck_list.cpp)
    target_include_directories(cards_tactical_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_tactical_benchmark PRIVATE cards_priority)
    add_test(NAME cards_tactical_fixtures COMMAND cards_tactical_benchmark --verify)

    set(CARDS_PYTHON_EXECUTABLE "" CACHE FILEPATH "Python executable for optional reference checks")
    set(CARDS_PYTHON_REFERENCE_DIR "" CACHE PATH "Cards directory in a separate Python reference checkout")
    if(CARDS_PYTHON_EXECUTABLE AND CARDS_PYTHON_REFERENCE_DIR)
        if(NOT EXISTS "${CARDS_PYTHON_REFERENCE_DIR}/game/cards/rule_catalog.py")
            message(FATAL_ERROR "CARDS_PYTHON_REFERENCE_DIR must point to Cards on the compatible python branch")
        endif()
        if(NOT EXISTS "${CARDS_PYTHON_REFERENCE_DIR}/native/tools/catalog/generate_rule_catalog.py")
            message(FATAL_ERROR "The Python reference checkout must contain the native checks and catalog tools")
        endif()
        function(cards_add_python_check name script)
            add_test(NAME "${name}"
                COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CARDS_PYTHON_REFERENCE_DIR}"
                    "CARDS_NATIVE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
                    "${CARDS_PYTHON_EXECUTABLE}" -B "${CARDS_PYTHON_REFERENCE_DIR}/native/${script}" ${ARGN})
        endfunction()

        cards_add_python_check(cards_shared_rule_catalog tools/catalog/generate_rule_catalog.py --check)
        cards_add_python_check(cards_python_differential checks/differential.py
            "$<TARGET_FILE:cards_priority>" --repeat 1)
        cards_add_python_check(cards_python_setup_differential checks/setup_differential.py
            "$<TARGET_FILE:cards_priority>" --duels)
        cards_add_python_check(cards_native_tournament checks/tournament_test.py
            "$<TARGET_FILE:cards_priority>" "${CMAKE_CURRENT_BINARY_DIR}" "$<TARGET_FILE:cards_native>")
        cards_add_python_check(cards_native_policy_value checks/policy_value_test.py "$<TARGET_FILE:cards_priority>")
        cards_add_python_check(cards_native_encoder checks/encoder_test.py "$<TARGET_FILE:cards_priority>")
        cards_add_python_check(cards_native_entity_encoder checks/entity_encoder_test.py "$<TARGET_FILE:cards_priority>")
        set_tests_properties(cards_native_policy_value cards_native_encoder cards_native_entity_encoder
            PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# Test-only: stage schema-10 fixture tables and copy native_r1_probe.cpp into
# checks before enabling. Never turn on for installed or training catalogs.
option(CARDS_R1_FIXTURE "Build the experimental semantic VM runtime fixture" OFF)
if(BUILD_TESTING AND CARDS_R1_FIXTURE)
    add_executable(cards_r1_probe checks/native_r1_probe.cpp)
    target_include_directories(cards_r1_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_r1_probe PRIVATE cards_priority)
    add_test(NAME cards_r1_probe COMMAND cards_r1_probe)
endif()

# Same public-action probe built against reference and linked staged catalogs.
option(CARDS_R1_LINKED_PROBE "Build the staged whole-catalog differential probe" OFF)
if(BUILD_TESTING AND CARDS_R1_LINKED_PROBE)
    add_executable(cards_r1_linked_probe checks/native_linked_probe.cpp)
    target_include_directories(cards_r1_linked_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_r1_linked_probe PRIVATE cards_priority)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/checks/native_r1j_event_probe.cpp")
        add_executable(cards_r1j_event_probe checks/native_r1j_event_probe.cpp)
        target_include_directories(cards_r1j_event_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(cards_r1j_event_probe PRIVATE cards_priority)
        add_test(NAME cards_r1j_event_probe COMMAND cards_r1j_event_probe)
    endif()
endif()
