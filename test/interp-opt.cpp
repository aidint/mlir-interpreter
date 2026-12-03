//===- interp-opt.cpp - mlir-opt with folding through the engine ---------===//
//
// A proof of concept (MLIR-38): `-canonicalize` folds `scf.for` by querying
// the engine.
//
//===----------------------------------------------------------------------===//

#include "InterpTestDialect.h"
#include "interpreter/Dialects/Arith/ArithEval.h"
#include "interpreter/Dialects/Builtin/BuiltinAttrEval.h"
#include "interpreter/Dialects/SCF/SCFEval.h"
#include "interpreter/Fold/SCFEvalFold.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::interpreter;

int main(int argc, char **argv) {
  registerCanonicalizerPass();

  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, scf::SCFDialect,
                  interp_test::InterpTestDialect>();
  registerArithEvalExternalModels(registry);
  registerBuiltinAttrEvalExternalModels(registry);
  registerSCFEvalExternalModels(registry);
  registerSCFEvalFolding(registry);

  return asMainReturnCode(
      MlirOptMain(argc, argv, "Folds scf.for through the engine\n", registry));
}
