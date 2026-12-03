#ifndef INTERPRETER_MATERIALIZABLEEVALVALUEINTERFACE_H
#define INTERPRETER_MATERIALIZABLEEVALVALUEINTERFACE_H

#include "interpreter/EvalValue.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/InterfaceSupport.h"
#include "mlir/Support/TypeID.h"

#include "llvm/Support/Casting.h"

namespace mlir::interpreter {

class MaterializableEvalValueInterface;

struct MaterializableEvalValueInterfaceTraits {
  struct Concept {
    Attribute (*toAttribute)(const Concept *impl, EvalValue value, Type type);
  };

  template <typename ConcreteValue> struct Model : public Concept {
    using Interface = MaterializableEvalValueInterface;
    Model() : Concept{toAttribute} {}
    static Attribute toAttribute(const Concept *, EvalValue value, Type type) {
      return llvm::cast<ConcreteValue>(value).toAttribute(type);
    }
  };

  template <typename ConcreteModel> struct FallbackModel : public Concept {
    using Interface = MaterializableEvalValueInterface;
    FallbackModel() : Concept{toAttribute} {}
    static Attribute toAttribute(const Concept *impl, EvalValue value,
                                 Type type) {
      return static_cast<const ConcreteModel *>(impl)->toAttribute(value, type);
    }
  };

  /// A model attached to a value class from outside it, through
  /// `EvalContext::attachInterface`. `ConcreteModel` defines
  /// `Attribute toAttribute(EvalValue value, Type type) const`.
  template <typename ConcreteModel, typename ConcreteValue>
  struct ExternalModel : public FallbackModel<ConcreteModel> {};
};

/// This class represents a value with an attribute form, such as an integer
/// that materializes as an `IntegerAttr`. It is optional: a class that doesn't
/// implement it has no attribute form. A class declares it among its traits,
/// or a third party attaches an external model to a class it doesn't own.
class MaterializableEvalValueInterface
    : public EvalValueInterface<MaterializableEvalValueInterface,
                                MaterializableEvalValueInterfaceTraits> {
public:
  using Base::Base;

  /// Returns the attribute this value denotes as `type`, or null when `type`
  /// doesn't fit it, e.g. a width mismatch. Values `isEqual` matches
  /// materialize identically.
  Attribute toAttribute(Type type) const {
    return getImpl()->toAttribute(getImpl(), *this, type);
  }
};

} // namespace mlir::interpreter

MLIR_DECLARE_EXPLICIT_TYPE_ID(
    mlir::interpreter::MaterializableEvalValueInterface)

#endif
