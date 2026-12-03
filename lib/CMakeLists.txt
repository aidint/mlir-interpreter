add_library(InterpreterInterfaces
  EvalValueStorageAllocator.cpp
  Interfaces/MaterializableEvalValueInterface.cpp
  Interfaces/EvaluableOpInterface.cpp
  Interfaces/EvaluableAttrInterface.cpp)

add_dependencies(InterpreterInterfaces
  MLIREvaluableOpInterfaceIncGen
  MLIREvaluableAttrInterfaceIncGen)

target_include_directories(InterpreterInterfaces PUBLIC
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_BINARY_DIR}/include")

target_link_libraries(InterpreterInterfaces PUBLIC
  mlir-submodule
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRSupport)

add_library(Interpreter
  Engine.cpp
  EvalCache.cpp
  EvalCacheKey.cpp
  EvalContext.cpp)

target_link_libraries(Interpreter PUBLIC
  InterpreterInterfaces
  MLIRFuncDialect)

add_subdirectory(Dialects)
