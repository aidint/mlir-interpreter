// RUN: interp-opt %s --split-input-file -canonicalize -interp-fold-remarks \
// RUN:   -verify-diagnostics --mlir-disable-threading | FileCheck %s

// Folding through the engine, a proof of concept (MLIR-38). Each fold of an
// scf.for reports its cache outcome as a remark.

// Folding %r erases it, and %s still hits its entry: entries hold no
// reference to the IR.

// CHECK-LABEL: func.func @erase_then_hit
// CHECK-NEXT:    %[[C20:.*]] = arith.constant 20 : index
// CHECK-NEXT:    return %[[C20]], %[[C20]] : index, index
func.func @erase_then_hit() -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  // expected-remark @below {{cache miss: 20}}
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (index) {
    %n = arith.addi %a, %c5 : index
    scf.yield %n : index
  }
  // expected-remark @below {{cache hit: 20}}
  %s = scf.for %j = %c0 to %c4 step %c1 iter_args(%b = %c0) -> (index) {
    %m = arith.addi %b, %c5 : index
    scf.yield %m : index
  }
  return %r, %s : index, index
}

// -----

// canonicalize -> fold -> engine -> canonicalize -> fold -> engine. The first
// fold gets unknown, since fold_only_identity has no evaluation model. Its own
// folder then returns %n, so the driver erases it and revisits %r. Same op,
// same value, but a different body, so the second fold misses the stale
// unknown.

// CHECK-LABEL: func.func @rounds
// CHECK-NEXT:    %[[C20:.*]] = arith.constant 20 : index
// CHECK-NEXT:    return %[[C20]] : index
func.func @rounds() -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  // expected-remark @below {{cache miss: unknown}}
  // expected-remark @below {{cache miss: 20}}
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (index) {
    %n = arith.addi %a, %c5 : index
    %f = interp_test.fold_only_identity %n : index
    scf.yield %f : index
  }
  return %r : index
}
