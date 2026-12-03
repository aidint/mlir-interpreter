#include "interpreter/Fold/SCFEvalFold.h"

#include "interpreter/Dialects/Builtin/BuiltinEvalValues.h"
#include "interpreter/Engine.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/FoldInterfaces.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"

using namespace mlir;
using namespace mlir::interpreter;

static llvm::cl::opt<bool> foldRemarks(
    "interp-fold-remarks",
    llvm::cl::desc("Emit a remark with the cache outcome of each scf.for fold"),
    llvm::cl::init(false));

static constexpr uint64_t kFoldBudget = 1000;

static StringRef stringifyOutcome(CacheOutcome outcome) {
  switch (outcome) {
  case CacheOutcome::None:
    return "none";
  case CacheOutcome::Hit:
    return "hit";
  case CacheOutcome::Miss:
    return "miss";
  }
  llvm_unreachable("unknown cache outcome");
}

/// Returns `answer` as an attribute of `type`, or null when it isn't a known
/// integer.
static Attribute toAttribute(const Answer &answer, Type type) {
  if (!answer.completed() || answer.isUnknown() ||
      !isa<IntegerType, IndexType>(type))
    return {};
  auto value = dyn_cast<IntEvalValue>(answer.getValue());
  return value ? IntegerAttr::get(type, value.getValue()) : Attribute();
}

namespace {

/// This class represents the folder SCF falls back to for an op whose own
/// fold hook fails or doesn't exist, as `scf.for`'s doesn't. It folds
/// `scf.for` by querying the engine. It owns the `EvalContext`: the dialect
/// owns the interface and the `MLIRContext` owns the dialect, so the cache
/// lives as long as the `MLIRContext` and every fold shares it.
struct SCFEvalFoldInterface : DialectFoldInterface {
  SCFEvalFoldInterface(Dialect *dialect)
      : DialectFoldInterface(dialect), evalContext(dialect->getContext()) {
    registerBuiltinEvalValues(evalContext);
  }

  LogicalResult fold(Operation *op, ArrayRef<Attribute>,
                     SmallVectorImpl<OpFoldResult> &results) const final {
    if (!isa<scf::ForOp>(op))
      return failure();
    // One engine per fold: its per-query state points into the IR, which the
    // driver rewrites between folds. Only the cache is shared.
    Engine engine(evalContext, kFoldBudget);
    SmallVector<OpFoldResult> folded;
    for (OpResult result : op->getResults()) {
      CacheOutcome outcome;
      Answer answer = engine.query(result, outcome);
      Attribute attr = toAttribute(answer, result.getType());
      if (foldRemarks) {
        InFlightDiagnostic remark = op->emitRemark()
                                    << "cache " << stringifyOutcome(outcome)
                                    << ": ";
        if (attr)
          remark << llvm::toString(cast<IntegerAttr>(attr).getValue(), 10,
                                   /*Signed=*/true);
        else
          remark << (answer.isUnknown() ? "unknown"
                                        : stringifyEvalStatus(answer.status));
      }
      if (!attr)
        return failure();
      folded.push_back(attr);
    }
    results.append(folded);
    return success();
  }

  mutable EvalContext evalContext;
};

} // namespace

void mlir::interpreter::registerSCFEvalFolding(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *, scf::SCFDialect *dialect) {
    dialect->addInterfaces<SCFEvalFoldInterface>();
  });
}
