#include "interpreter/Dialects/Builtin/BuiltinEvalValues.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

MLIR_DEFINE_EXPLICIT_TYPE_ID(mlir::interpreter::IntEvalValue)

namespace mlir::interpreter {

Attribute IntEvalValue::toAttribute(Type type) const {
  // `IntegerAttr::get` asserts that the widths match, and stores `index` in
  // 64 bits.
  unsigned width;
  if (auto integerType = dyn_cast<IntegerType>(type))
    width = integerType.getWidth();
  else if (isa<IndexType>(type))
    width = IndexType::kInternalStorageBitWidth;
  else
    return {};
  if (getValue().getBitWidth() != width)
    return {};
  return IntegerAttr::get(type, getValue());
}

void registerBuiltinEvalValues(EvalContext &ctx) {
  ctx.registerEvalValues<IntEvalValue>();
}

} // namespace mlir::interpreter
