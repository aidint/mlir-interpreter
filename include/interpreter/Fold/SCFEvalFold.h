#ifndef INTERPRETER_FOLD_SCFEVALFOLD_H
#define INTERPRETER_FOLD_SCFEVALFOLD_H

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace mlir::interpreter {

/// Folds `scf.for` by querying the engine, through SCF's fallback folder. A
/// proof of concept for folding during canonicalization (MLIR-38).
void registerSCFEvalFolding(DialectRegistry &registry);

} // namespace mlir::interpreter

#endif
