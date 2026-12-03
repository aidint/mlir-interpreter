#ifndef INTERPRETER_DIALECTS_BUILTIN_BUILTINEVALVALUES_H
#define INTERPRETER_DIALECTS_BUILTIN_BUILTINEVALVALUES_H

#include "interpreter/EvalContext.h"
#include "interpreter/EvalValue.h"
#include "interpreter/Interfaces/MaterializableEvalValueInterface.h"

#include "llvm/ADT/APInt.h"

namespace mlir::interpreter {

namespace detail {

struct IntEvalValueStorage : public EvalValueStorage {
  IntEvalValueStorage(APInt value) : value(std::move(value)) {}
  APInt value;
};

} // namespace detail

/// This class represents an integer or `index` value of any width. Values
/// with the same width and bits are equal, and materialize as an `IntegerAttr`.
class IntEvalValue
    : public EvalValueBase<IntEvalValue, detail::IntEvalValueStorage,
                           MaterializableEvalValueInterface::Trait> {
public:
  using Base::Base;

  const APInt &getValue() const { return getImpl()->value; }

  bool isEqual(IntEvalValue other) const {
    const APInt &rhs = other.getValue();
    return getValue().getBitWidth() == rhs.getBitWidth() && getValue() == rhs;
  }

  llvm::hash_code hash() const { return llvm::hash_value(getValue()); }

  /// Returns an `IntegerAttr` of `type`, or null unless `type` is an integer
  /// type of this value's width, or `index` and this value is 64 bits wide.
  Attribute toAttribute(Type type) const;
};

void registerBuiltinEvalValues(EvalContext &ctx);

} // namespace mlir::interpreter

MLIR_DECLARE_EXPLICIT_TYPE_ID(mlir::interpreter::IntEvalValue)

#endif
