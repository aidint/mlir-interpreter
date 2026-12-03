#ifndef INTERPRETER_EVALCONTEXT_H
#define INTERPRETER_EVALCONTEXT_H

#include "interpreter/EvalValueStorageAllocator.h"

#include "mlir/Support/InterfaceSupport.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/DenseMap.h"

#include <cassert>
#include <memory>

namespace mlir {
class MLIRContext;
} // namespace mlir

namespace mlir::interpreter {

class AbstractEvalValue;
class EvalValueStorageAllocator;

namespace detail {
class EvalCache;
class EvalValueStorage;
} // namespace detail

class EvalContext {
public:
  explicit EvalContext(MLIRContext *mlirContext);
  EvalContext(const EvalContext &) = delete;
  EvalContext &operator=(const EvalContext &) = delete;
  ~EvalContext();

  MLIRContext *getMLIRContext() const { return mlirContext; }

  template <typename... Ts> void registerEvalValues() {
    (registerAbstractEvalValue<Ts>(), ...);
  }

  template <typename T> bool isRegistered() const {
    return abstractEvalValues.contains(TypeID::get<T>());
  }

  template <typename T> const AbstractEvalValue &getAbstractEvalValue() const {
    auto it = abstractEvalValues.find(TypeID::get<T>());
    assert(it != abstractEvalValues.end() &&
           "value class not registered in context");
    return *it->second;
  }

  template <typename T, typename... Models> void attachInterface() {
    auto it = abstractEvalValues.find(TypeID::get<T>());
    assert(it != abstractEvalValues.end() &&
           "value class not registered in context");
    it->second->template attachInterface<Models...>();
  }

  void clearCache();

private:
  friend class Engine;

  /// Returns the cache shared by every engine on this context. Cached values
  /// live until the context dies, so answers borrowing them never dangle.
  detail::EvalCache &getCache() { return *cache; }

  using CloneFn = detail::EvalValueStorage *(*)(
      EvalValueStorageAllocator &, const detail::EvalValueStorage &);
  using HashFn = AbstractEvalValue::HashFn;
  using IsEqualFn = AbstractEvalValue::IsEqualFn;
  using ToAttributeFn = AbstractEvalValue::ToAttributeFn;

  template <typename T> void registerAbstractEvalValue() {
    TypeID typeID = TypeID::get<T>();
    if (abstractEvalValues.contains(typeID))
      return;
    using StorageT = typename T::ImplType;
    auto clone = +[](EvalValueStorageAllocator &allocator,
                     const detail::EvalValueStorage &storage) {
      return static_cast<detail::EvalValueStorage *>(
          allocator.cloneStorage<StorageT>(
              static_cast<const StorageT *>(&storage)));
    };
    insertAbstractEvalValue(typeID, T::getInterfaceMap(), clone, T::getHashFn(),
                            T::getIsEqualFn(), T::getToAttributeFn());
  }

  void insertAbstractEvalValue(TypeID typeID,
                               ::mlir::detail::InterfaceMap &&interfaceMap,
                               CloneFn clone, HashFn hash, IsEqualFn isEqual,
                               ToAttributeFn toAttribute);

  MLIRContext *mlirContext;
  DenseMap<TypeID, std::unique_ptr<AbstractEvalValue>> abstractEvalValues;
  std::unique_ptr<detail::EvalCache> cache;
};

} // namespace mlir::interpreter

#endif
