# Folding through the engine, a proof of concept (MLIR-38).
add_library(InterpreterFold SCFEvalFold.cpp)

target_link_libraries(InterpreterFold PUBLIC
  Interpreter
  InterpreterBuiltin
  MLIRSCFDialect)
