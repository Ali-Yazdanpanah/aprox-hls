# MLIR Transformation Writing Skill

## Purpose

Write MLIR transformations that are correct, idiomatic, maintainable,
verifiable, and appropriate for the abstraction level of the IR.

The central principle is:

> Perform a transformation at the highest abstraction level where the
> required semantic information is still explicit, then lower
> progressively when lower-level implementation details become
> necessary.

This skill is intended for custom MLIR dialects, canonicalization
patterns, rewrite patterns, dialect conversion, lowering passes, and
transformation pipelines.

------------------------------------------------------------------------

## 1. Start With the Transformation Contract

Before writing C++, define:

### Source

What operation(s) does the transformation match?

Example:

``` text
mydialect.add
```

### Target

What operation(s) should replace them?

Example:

``` text
arith.addi
```

### Preconditions

What must be true for the rewrite to be valid?

Examples:

-   operands have the expected types
-   result type is supported
-   required attributes exist
-   operands are ranked tensors
-   shapes are compatible
-   a particular memory space is available

### Postconditions

What must be true after the rewrite?

Examples:

-   the old operation no longer exists
-   result uses are replaced
-   type semantics are preserved
-   the resulting IR satisfies the target dialect's verifier

### Legality

Ask:

> Is this a local rewrite, or is this a conversion between
> dialects/abstraction levels?

Use a simple `RewritePattern` when the transformation is naturally
local.

Use `ConversionPattern` / `applyPartialConversion` / related conversion
infrastructure when the transformation participates in dialect
conversion and legality is part of the problem.

------------------------------------------------------------------------

## 2. Choose the Correct Abstraction Level

Do not lower merely because you can.

For:

``` text
my.matmul
```

prefer transformations that preserve matrix semantics while matrix-level
decisions are still needed.

For example:

``` text
my.matmul
    ↓
tiled my.matmul
```

may be preferable to immediately producing:

``` text
scf.for
  scf.for
    scf.for
```

if later transformations still need explicit matrix semantics.

A useful rule:

  Decision                Prefer this level
  ----------------------- -------------------
  Model/operator fusion   Domain/tensor
  Quantization            Tensor/domain
  Layout transformation   Tensor/Linalg
  Matmul tiling           Linalg/loop
  Loop interchange        SCF/Affine
  Buffer promotion        MemRef
  Vectorization           Vector
  GPU mapping             GPU
  Instruction selection   Low level

The transformation should expose exactly the information needed by the
next optimization stage.

------------------------------------------------------------------------

## 3. Understand the IR Before Coding

For the operation being transformed, determine:

1.  operands
2.  results
3.  attributes
4.  regions
5.  operand/result types
6.  traits
7.  interfaces
8.  side effects
9.  memory effects
10. verification rules
11. whether the operation is terminator-like
12. whether it has nested operations

Do not guess the generated accessor names.

For a TableGen operation such as:

``` tablegen
def AddOp : MyDialect_Op<"add"> {
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
}
```

the generated C++ API normally exposes operation-specific accessors such
as:

``` cpp
op.getLhs()
op.getRhs()
op.getResult()
```

Use the generated API rather than manually indexing operands/results
when a named accessor exists.

------------------------------------------------------------------------

## 4. Prefer the Smallest Correct Transformation

A good transformation should do one thing.

Bad:

``` text
Rewrite add
+ infer types
+ change layouts
+ allocate buffers
+ vectorize
+ lower to LLVM
```

Better:

``` text
Pattern 1:
my.add → arith.addi

Pattern 2:
tensor layout → desired layout

Pattern 3:
linalg.matmul → tiled linalg.matmul

Pattern 4:
vector → LLVM
```

Small transformations compose better and are easier to test.

------------------------------------------------------------------------

## 5. Local Rewrite Pattern

For a simple local rewrite, use `OpRewritePattern`.

Example:

``` cpp
struct ConvertAddOp : OpRewritePattern<my::AddOp> {
  using OpRewritePattern<my::AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      my::AddOp op,
      PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::AddIOp>(
        op,
        op.getLhs(),
        op.getRhs());

    return success();
  }
};
```

Conceptually:

``` text
my.add(%a, %b)
        ↓
arith.addi %a, %b
```

Use this style when:

-   the source operation has a straightforward replacement
-   operand/result types are already compatible
-   no broader conversion legality is needed

------------------------------------------------------------------------

## 6. Match First, Rewrite Second

Keep the structure mentally separate:

``` text
match
  ↓
verify assumptions
  ↓
construct replacement
  ↓
replace source
```

Avoid creating IR before knowing that the transformation can succeed.

For example:

``` cpp
if (!isSupportedType(op.getType()))
  return failure();

rewriter.replaceOpWithNewOp<...>(...);
return success();
```

If a pattern fails to match, it should normally leave the IR unchanged.

------------------------------------------------------------------------

## 7. Prefer Declarative Matching When Appropriate

For simple structural rewrites, MLIR's declarative rewrite facilities
can reduce boilerplate.

Conceptually:

``` text
source operation
      ↓
pattern
      ↓
replacement operation
```

Use C++ when:

-   matching requires nontrivial logic
-   custom analysis is required
-   replacement construction is complicated
-   dynamic legality matters

Use declarative patterns when the transformation is naturally expressed
as a structural rewrite.

Do not force either approach.

------------------------------------------------------------------------

## 8. Rewrite vs Lowering

A pass does not necessarily mean lowering.

A pass may:

-   canonicalize
-   fold constants
-   remove redundant operations
-   fuse operations
-   tile operations
-   distribute work
-   change layouts
-   bufferize
-   legalize dialects
-   lower to another abstraction level
-   perform analysis
-   annotate IR

Therefore:

``` text
pass ≠ lowering
```

Lowering is one possible purpose of a pass.

------------------------------------------------------------------------

## 9. Dialect Conversion

Use dialect conversion when the transformation is part of moving from
one dialect/representation to another.

Typical structure:

``` cpp
ConversionTarget target(getContext());

target.addIllegalDialect<my::MyDialect>();
target.addLegalDialect<arith::ArithDialect>();

RewritePatternSet patterns(&getContext());
patterns.add<ConvertAddOp>(&getContext());

if (failed(applyPartialConversion(
        getOperation(),
        target,
        std::move(patterns))))
  signalPassFailure();
```

The conceptual model is:

``` text
Source IR
   ↓
patterns
   ↓
Target IR
```

while the conversion framework answers:

> Is the resulting IR legal?

------------------------------------------------------------------------

## 10. Conversion Target Is a Contract

Do not mark everything legal just to make the conversion pass.

The target should express the intended boundary.

Example:

``` cpp
target.addIllegalDialect<my::MyDialect>();
target.addLegalDialect<arith::ArithDialect>();
```

This means:

> After this conversion, `my` operations of the targeted kind must not
> remain, while `arith` operations are accepted.

If the conversion succeeds despite source operations remaining, your
legality specification may be too permissive.

------------------------------------------------------------------------

## 11. Partial vs Full Conversion

Use the conversion mode that matches the pass contract.

### Full conversion

Use when the pass promises that all illegal operations are eliminated.

Conceptually:

``` text
Illegal source operations
        ↓
ALL converted
        ↓
legal IR
```

### Partial conversion

Use when:

-   some source operations may intentionally remain
-   multiple passes progressively lower the IR
-   the pass only establishes part of a larger lowering

The important question is:

> What does this pass promise to make legal?

------------------------------------------------------------------------

## 12. Type Conversion Is a Separate Concern

An operation conversion may change types.

Example:

``` text
tensor<T>
    ↓
memref<T>
```

or:

``` text
index
    ↓
i64
```

Do not assume that replacing an operation is enough.

Ask:

``` text
Do operands change type?
Do results change type?
Do nested regions change type?
Do block arguments change type?
```

When types change systematically, use MLIR's type-conversion machinery
rather than manually patching every use.

------------------------------------------------------------------------

## 13. 1-to-1, 1-to-N, and N-to-1 Transformations

Do not assume every transformation is:

``` text
one op → one op
```

### 1-to-1

``` text
my.add → arith.addi
```

### 1-to-N

``` text
my.matmul
   ↓
loop
loop
loop
```

### N-to-1

``` text
op A
op B
op C
   ↓
fused operation
```

For fusion, pay particular attention to:

-   operand dependencies
-   side effects
-   dominance
-   shape compatibility
-   memory effects
-   result replacement

------------------------------------------------------------------------

## 14. Preserve Semantics, Not Syntax

The goal is not:

> Make the textual IR look different.

The goal is:

> Preserve the program's intended semantics while changing its
> representation or execution strategy.

Before accepting a transformation, check:

### Values

Are all uses connected to the correct new values?

### Types

Are types semantically equivalent or intentionally converted?

### Shapes

Are dynamic/static dimensions handled correctly?

### Memory

Did the transformation change aliasing or memory effects?

### Side effects

Did reordering or duplication change observable behavior?

### Control flow

Did the transformation preserve dominance and reachability?

------------------------------------------------------------------------

## 15. Do Not Hide Invalid Assumptions

Avoid code such as:

``` cpp
auto type = cast<SomeType>(value.getType());
```

unless the pattern's match conditions guarantee that type.

Prefer:

``` cpp
auto type = dyn_cast<SomeType>(value.getType());
if (!type)
  return failure();
```

when the input is not statically guaranteed.

Use `cast<>` when violating the assumption indicates a compiler bug or
an impossible IR state.

Use `dyn_cast<>` when the input can legitimately be something else.

------------------------------------------------------------------------

## 16. Build Replacement Operations With the Rewriter

Prefer:

``` cpp
rewriter.replaceOpWithNewOp<arith::AddIOp>(
    op,
    lhs,
    rhs);
```

or:

``` cpp
rewriter.create<SomeOp>(...);
rewriter.replaceOp(...);
```

rather than directly mutating the IR behind the rewriter's back.

The rewriter tracks:

-   insertion points
-   replacements
-   erasures
-   uses
-   pattern application

Use the rewriter as the transformation's IR mutation interface.

------------------------------------------------------------------------

## 17. Be Explicit About Insertion Points

Before creating operations, know where they belong.

For example:

``` cpp
rewriter.setInsertionPoint(op);
```

or:

``` cpp
rewriter.setInsertionPointAfter(op);
```

A replacement should generally be created where its operands dominate it
and where its lifetime/side effects make sense.

------------------------------------------------------------------------

## 18. Handle Regions Carefully

For operations containing regions:

``` text
op
 └── region
      └── block
           ├── op
           ├── op
           └── terminator
```

a transformation may need to deal with:

-   block arguments
-   captured SSA values
-   terminators
-   nested operations
-   region argument type conversion
-   dominance

Do not treat region-bearing operations like simple arithmetic
operations.

------------------------------------------------------------------------

## 19. Dynamic Shapes Are a First-Class Concern

For tensor transformations, distinguish:

``` text
tensor<32x64xf32>
```

from:

``` text
tensor<?x64xf32>
```

Do not accidentally turn dynamic dimensions into compile-time constants.

Use appropriate shape utilities and preserve dynamic information unless
the transformation has proven the dimension.

------------------------------------------------------------------------

## 20. Canonicalization Should Be Conservative

Canonicalization should generally produce a simpler, more normalized
representation.

Good examples:

``` text
x + 0 → x
x * 1 → x
reshape(reshape(x)) → simplified form
```

Avoid putting expensive global optimization into canonicalization.

Canonicalization should be:

-   terminating
-   deterministic enough for compiler use
-   local where possible
-   semantics-preserving

------------------------------------------------------------------------

## 21. Avoid Creating Optimization Loops

A dangerous pair is:

``` text
A → B
B → A
```

or more subtly:

``` text
A → B
B canonicalizes into A
```

A rewrite system should have a clear direction toward a canonical or
lower representation.

Ask:

> Can this pattern recreate the form that another pattern matches?

If yes, redesign the patterns or establish a canonical direction.

------------------------------------------------------------------------

## 22. Use Verification Aggressively

Every custom operation should have a verifier where appropriate.

After a transformation, verify:

``` text
mlir-opt input.mlir
```

and use MLIR's verifier.

For development, test invalid IR too.

A transformation should not merely work on perfect input; it should
reject or safely ignore unsupported IR.

------------------------------------------------------------------------

## 23. Test Transformations With Small IR

For a transformation:

``` text
my.add → arith.addi
```

create a tiny test containing:

``` text
my.add
```

and check that the output contains:

``` text
arith.addi
```

Also test:

-   wrong operand type
-   unsupported result type
-   multiple uses
-   no uses
-   constants
-   dynamic shapes if relevant
-   nested regions if relevant

Keep tests small enough that failure is obvious.

------------------------------------------------------------------------

## 24. Prefer FileCheck-Style Tests

A useful pattern is:

``` mlir
// RUN: mlir-opt %s --my-lowering | FileCheck %s

// CHECK: arith.addi
// CHECK-NOT: my.add
```

Test the transformation's semantic contract, not irrelevant formatting.

Avoid overly brittle checks.

Prefer:

``` text
CHECK: arith.addi
```

over checking every whitespace detail or unrelated operation.

------------------------------------------------------------------------

## 25. Transformation Debugging Checklist

When a pattern does not fire, check in this order:

1.  Is the pattern registered?
2.  Is the pattern's source operation actually present?
3.  Does the operation belong to the expected dialect?
4.  Is the pattern added to the correct `RewritePatternSet`?
5.  Is the pass actually running?
6.  Is the operation inside a region you are not traversing?
7.  Does a preceding pattern already rewrite it?
8.  Does the match condition reject it?
9.  Is the conversion target making the expected operation
    legal/illegal?
10. Are types preventing the rewrite?
11. Is the pattern benefit/order relevant?
12. Is canonicalization removing or changing the operation first?

Use MLIR's debugging facilities and dump the IR between important
stages.

------------------------------------------------------------------------

## 26. Think in Terms of IR Invariants

Every transformation should have explicit invariants.

Example:

``` text
Before:
my.add has two i32 operands and returns i32.

After:
arith.addi has two i32 operands and returns i32.
```

For a lowering:

``` text
Before:
my.matmul represents NxMxK matrix multiplication.

After:
generated loop nest computes exactly the same NxMxK contraction.
```

The more complicated the transformation, the more important these
invariants become.

------------------------------------------------------------------------

## 27. Transformation Design Template

Before writing code, fill this out:

``` text
SOURCE:
    mydialect.foo

TARGET:
    arith.bar / linalg.baz / scf... 

ABSTRACTION LEVEL:
    ...

WHY THIS LEVEL:
    ...

MATCH CONDITIONS:
    ...

TYPE CONDITIONS:
    ...

SHAPE CONDITIONS:
    ...

SIDE-EFFECT CONDITIONS:
    ...

SEMANTIC INVARIANT:
    ...

LEGALITY AFTER TRANSFORMATION:
    ...

1-to-1 / 1-to-N / N-to-1:
    ...

CANONICALIZATION OR LOWERING:
    ...

TEST CASE:
    ...

EXPECTED IR:
    ...
```

If this cannot be clearly stated, the transformation design is probably
not ready for implementation.

------------------------------------------------------------------------

## 28. Example: `my.add → arith.addi`

### Design

``` text
Source:
    my.add

Target:
    arith.addi

Precondition:
    operands are iN integer values compatible with arith.addi

Semantic invariant:
    result has identical integer addition semantics

Transformation:
    replace source op with arith.addi
```

### Implementation

``` cpp
struct ConvertAddOp : OpRewritePattern<my::AddOp> {
  using OpRewritePattern<my::AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      my::AddOp op,
      PatternRewriter &rewriter) const override {

    auto lhs = op.getLhs();
    auto rhs = op.getRhs();

    if (!lhs.getType().isa<IntegerType>() ||
        lhs.getType() != rhs.getType())
      return failure();

    rewriter.replaceOpWithNewOp<arith::AddIOp>(
        op,
        lhs,
        rhs);

    return success();
  }
};
```

The important part is not the C++ syntax.

The important part is the reasoning:

``` text
my.add
  ↓
check assumptions
  ↓
arith.addi
  ↓
replace uses
  ↓
erase old op
```

------------------------------------------------------------------------

## 29. Example: `my.matmul → linalg.matmul`

This is more interesting.

Do not think:

``` text
replace text "my.matmul" with "linalg.matmul"
```

Think:

``` text
What semantic contract does my.matmul have?

What does linalg.matmul require?

Are shapes compatible?

Are tensor/memref semantics compatible?

How are operands/results represented?

Does the target operation use destination-passing style?

Do layouts match?

Do element types match?
```

Only after answering these questions should the pattern be implemented.

This is the difference between **IR manipulation** and **compiler
engineering**.

------------------------------------------------------------------------

## 30. Progressive Lowering Strategy

For a custom accelerator/compiler, prefer a pipeline such as:

``` text
mydialect
    ↓
domain optimization
    ↓
linalg/tensor
    ↓
tiling/layout transformations
    ↓
scf/affine
    ↓
bufferization
    ↓
vector/gpu/accelerator dialect
    ↓
low-level dialect
    ↓
LLVM / CIRCT / target backend
```

Do not create one enormous pass that performs every step.

Each boundary should have a reason.

------------------------------------------------------------------------

## 31. For Hardware Compilers

When targeting FPGA/ASIC hardware, explicitly preserve architectural
decisions until the compiler has completed the transformations that
depend on them.

For example:

``` text
matmul
  ↓
quantized matmul
  ↓
LUT matmul
  ↓
tiled LUT matmul
  ↓
processing-element mapping
  ↓
buffer/DMA representation
  ↓
hardware IR
  ↓
RTL
```

A transformation such as:

``` text
matmul → LUT matmul
```

is an architectural transformation.

A transformation such as:

``` text
LUT multiply → gates/LUT primitives
```

is an implementation-level transformation.

Do not confuse these levels.

------------------------------------------------------------------------

## 32. Golden Rule

Before writing a transformation, ask:

> **What information am I intentionally preserving, and what information
> am I intentionally exposing or discarding?**

For example:

``` text
my.matmul
```

preserves:

``` text
matrix semantics
shape
contraction structure
```

while:

``` text
scf.for
```

exposes:

``` text
iteration structure
```

and eventually:

``` text
vector
```

exposes:

``` text
SIMD/vector execution
```

and:

``` text
LLVM
```

exposes:

``` text
low-level machine-oriented implementation
```

A good MLIR transformation moves between these representations
deliberately.

------------------------------------------------------------------------

## 33. Final Review Checklist

Before considering a transformation complete:

### Design

-   [ ] Correct abstraction level
-   [ ] Clear source and target
-   [ ] Clear semantic invariant
-   [ ] Preconditions documented
-   [ ] Legality understood

### Implementation

-   [ ] Uses the rewriter correctly
-   [ ] Uses generated accessors where appropriate
-   [ ] Handles types correctly
-   [ ] Handles dynamic shapes where relevant
-   [ ] Handles regions/control flow correctly
-   [ ] Does not violate dominance
-   [ ] Does not accidentally change side effects
-   [ ] Does not create rewrite cycles

### Conversion

-   [ ] Conversion target reflects the intended contract
-   [ ] Illegal dialects/ops are correctly specified
-   [ ] Type conversion is handled explicitly when needed
-   [ ] Partial/full conversion choice is intentional

### Testing

-   [ ] Positive test
-   [ ] Negative/unsupported case
-   [ ] Multiple uses
-   [ ] Nested case if relevant
-   [ ] FileCheck assertions
-   [ ] Verifier succeeds
-   [ ] No unintended source operations remain

### Architecture

-   [ ] Transformation is small and composable
-   [ ] High-level semantics are preserved as long as needed
-   [ ] Lower-level details are introduced deliberately
-   [ ] Pass responsibilities are clear
-   [ ] The pass file is orchestration only; patterns live in pattern files
-   [ ] The number of registered passes is intentional, and no file name
        implies a pass that does not exist
-   [ ] Each composite operation has its own pattern
-   [ ] Pattern sets that must run in order are phases of one pass, with a test
        that fails when the order is wrong

------------------------------------------------------------------------

## Core Mental Model

The transformation writer's job is not merely:

``` text
"change operation A into operation B"
```

It is:

``` text
       preserve useful semantics
                 │
                 ▼
        choose the right level
                 │
                 ▼
          analyze invariants
                 │
                 ▼
             rewrite IR
                 │
                 ▼
       establish new invariants
                 │
                 ▼
      expose the next useful level
```

That is the mindset to use when writing MLIR transformations.


---

# 34. Writing MLIR Passes

A transformation and a pass are related, but they are not the same thing.

A useful mental model is:

```text
PASS
 │
 ├── analysis
 │
 ├── transformation
 │    ├── rewrite patterns
 │    ├── conversion patterns
 │    └── direct IR manipulation
 │
 └── verification / failure handling
```

A transformation changes the IR.

A pass is a compiler component that defines **where, when, and under what contract** those changes or analyses are performed.

---

## 35. What Is a Pass?

A pass is an independently executable compiler stage operating on some IR operation.

Conceptually:

```text
input IR
   ↓
pass
   ↓
output IR
```

The pass may:

- transform IR
- analyze IR
- annotate IR
- canonicalize IR
- lower IR
- perform conversion
- run optimization
- verify or establish invariants

Therefore:

```text
pass ≠ transformation
```

and:

```text
lowering ≠ pass
```

A lowering is a kind of transformation strategy that is usually implemented by one or more passes.

---

## 36. Pass Scope

Choose the narrowest operation scope that naturally contains the work.

Common choices include:

```text
Module
Function
Custom operation
```

For example:

```cpp
struct LowerMyDialectPass
    : PassWrapper<LowerMyDialectPass,
                  OperationPass<ModuleOp>> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Transform module.
  }
};
```

A function-scoped pass might instead operate on:

```cpp
OperationPass<func::FuncOp>
```

The scope matters because it determines:

- what `getOperation()` returns
- what analyses are naturally available
- what isolation boundaries exist
- how often the pass executes

---

## 37. Pass Lifecycle

Think of a pass as:

```text
construct
   ↓
initialize
   ↓
run on operation
   ↓
verify
   ↓
finish
```

The central implementation method is normally:

```cpp
void runOnOperation() override;
```

Inside it, the pass should:

1. obtain its operation
2. inspect or analyze IR
3. construct transformations
4. apply transformations
5. establish the pass's output invariant
6. signal failure if its contract cannot be satisfied

---

## 38. Minimal Pass

A minimal pass looks conceptually like:

```cpp
struct MyPass
    : PassWrapper<MyPass,
                  OperationPass<ModuleOp>> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyPass)

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Work here.
  }

  StringRef getArgument() const final {
    return "my-pass";
  }

  StringRef getDescription() const final {
    return "Perform my transformation";
  }
};
```

The important separation is:

```text
Pass definition
     ↓
runOnOperation()
     ↓
transformation logic
```

For nontrivial passes, keep transformation logic in patterns/helpers rather than putting everything directly inside `runOnOperation()`.

---

## 39. Passes Should Have a Clear Contract

Before implementing a pass, define:

```text
INPUT:
    What IR is expected?

SCOPE:
    Module / function / operation?

PURPOSE:
    Analysis / canonicalization / optimization / lowering / conversion?

OUTPUT:
    What IR should remain?

INVARIANTS:
    What becomes true after the pass?

FAILURE:
    Under what conditions should the pass fail?

DEPENDENCIES:
    What dialects, analyses, or previous passes are required?
```

Example:

```text
Input:
    mydialect operations

Purpose:
    Lower my.add to arith.addi

Output:
    no targeted my.add operations remain

Invariant:
    all converted additions have equivalent integer semantics

Failure:
    unsupported operand/result type
```

This makes the pass architecture much easier to reason about.

---

# 40. A Pass Is Usually an Orchestrator

Prefer:

```cpp
void runOnOperation() override {
  RewritePatternSet patterns(&getContext());

  patterns.add<ConvertAddOp>(&getContext());
  patterns.add<ConvertMulOp>(&getContext());

  if (failed(applyPatternsGreedily(
          getOperation(),
          std::move(patterns)))) {
    signalPassFailure();
  }
}
```

rather than putting all matching logic directly into:

```cpp
runOnOperation()
```

This gives:

```text
Pass
 ├── registers patterns
 ├── establishes legality/configuration
 └── executes patterns
```

while each pattern handles one transformation.

Where the orchestration and the patterns live, and how a pass applies several
pattern sets, is section 58.

---

# 41. Pattern vs Pass Responsibility

A useful division is:

### Pattern

Answers:

> "How do I transform this particular operation?"

Example:

```text
my.add → arith.addi
```

### Pass

Answers:

> "When and where should these transformations run, and what must be true afterward?"

Example:

```text
Lower all supported mydialect operations
inside this module.
```

This distinction prevents giant, unmaintainable passes.

---

# 42. Pass With Canonicalization

A canonicalization pass may use:

```cpp
RewritePatternSet patterns(&getContext());

patterns.add<MyCanonicalPattern>(&getContext());

if (failed(applyPatternsGreedily(
        getOperation(),
        std::move(patterns)))) {
  signalPassFailure();
}
```

The goal is not necessarily lowering.

For example:

```text
my.add(x, 0)
       ↓
x
```

The pass establishes a simpler/canonical representation.

---

# 43. Pass With Dialect Conversion

A lowering pass often has this structure:

```cpp
void runOnOperation() override {
  ConversionTarget target(getContext());

  target.addIllegalDialect<my::MyDialect>();
  target.addLegalDialect<arith::ArithDialect>();

  RewritePatternSet patterns(&getContext());
  patterns.add<ConvertAddOp>(&getContext());

  if (failed(applyPartialConversion(
          getOperation(),
          target,
          std::move(patterns)))) {
    signalPassFailure();
  }
}
```

The responsibilities divide cleanly:

```text
Pass:
    What is legal?

Pattern:
    How is my.add converted?

Conversion framework:
    Did the resulting IR satisfy legality?
```

---

# 44. Pass Pipelines

Real compilers rarely consist of one pass.

They form pipelines:

```text
Input
  ↓
canonicalize
  ↓
high-level optimization
  ↓
tiling
  ↓
bufferization
  ↓
loop lowering
  ↓
vectorization
  ↓
GPU/accelerator lowering
  ↓
LLVM lowering
```

Pass ordering matters.

For example:

```text
tile
  ↓
vectorize
```

can be fundamentally different from:

```text
vectorize
  ↓
tile
```

because tiling changes the structure on which vectorization operates.

Therefore a pass pipeline is itself part of compiler design.

---

# 45. Pass Ordering Principle

Ask:

> What information does this pass require, and what information does it expose for later passes?

For example:

```text
high-level fusion
        ↓
tiling
        ↓
loop representation
        ↓
vectorization
```

This follows the MLIR principle:

```text
preserve useful abstraction
        ↓
perform transformations
        ↓
lower when appropriate
```

Do not order passes simply because they compile.

Order them according to information dependencies.

---

# 46. Dependent Dialects

If a pass creates or manipulates operations from another dialect, make its dialect dependencies explicit where appropriate.

Conceptually:

```cpp
void getDependentDialects(
    DialectRegistry &registry) const override {
  registry.insert<
      arith::ArithDialect,
      linalg::LinalgDialect>();
}
```

This communicates:

> This pass expects these dialects to be available.

It also helps make pass registration and compiler construction more robust.

---

# 47. Pass Options

Passes often need configurable behavior.

For example:

```text
--tile-size=32
--vector-width=8
--use-lut
--target=fpga
```

MLIR pass infrastructure supports typed pass options.

Conceptually:

```cpp
Option<int64_t> tileSize{
    *this,
    "tile-size",
    llvm::cl::desc("Tile size"),
    llvm::cl::init(32)};
```

Then:

```cpp
int64_t size = tileSize;
```

Options are preferable to hardcoding target-specific policy inside transformation code.

---

# 48. Analysis vs Transformation Passes

Not every pass changes the IR.

An analysis pass may answer:

```text
What is the cost of this operation?

Which values are live?

What dependencies exist?

Which loops are parallel?

Which operations can be fused?
```

The analysis can then be consumed by a later transformation.

Conceptually:

```text
IR
 ↓
Analysis
 ↓
information
 ↓
Transformation
 ↓
optimized IR
```

This separation is especially useful for compiler research and design-space exploration.

---

# 49. Example: Hardware Design-Space Exploration

For an FPGA compiler:

```text
my.matmul
```

might be analyzed by a pass that estimates:

```text
area
latency
BRAM usage
DSP usage
LUT usage
energy
```

Then a transformation pass could select:

```text
tiling = 16
PEs = 32
LUT arithmetic = true
```

Then lower the selected architecture.

The architecture therefore becomes:

```text
Analysis pass
      ↓
cost/model information
      ↓
decision
      ↓
transformation pass
      ↓
hardware-oriented IR
```

This is a good example of why passes are broader than transformations.

---

# 50. Failure Handling

A pass should distinguish between:

```text
Pattern does not apply
```

and:

```text
The pass cannot fulfill its contract
```

A pattern can normally return:

```cpp
return failure();
```

to mean:

> This pattern does not match this operation.

The pass should use:

```cpp
signalPassFailure();
```

when the pass itself cannot meet its promised output invariant.

This distinction is important.

For example:

```text
my.add with supported type
    → pattern succeeds

my.add with unsupported type
    → pattern does not apply
```

But if the pass contract says:

> All `my.add` operations must be lowered,

then leaving an unsupported `my.add` may cause the conversion to fail.

---

# 51. Passes and Verification

A good pass establishes a predictable IR invariant.

Example:

```text
Before:
my.add
my.mul
my.matmul

After:
arith.addi
arith.muli
linalg.matmul
```

If the pass claims that:

```text
my.add
my.mul
```

are eliminated, verify that they are actually gone.

Do not rely solely on the absence of crashes.

The output IR itself is part of the pass's contract.

---

# 52. Nested Operations and Pass Scope

Suppose the pass operates on:

```text
module
 ├── func @foo
 │    ├── my.add
 │    └── my.mul
 │
 └── func @bar
      └── my.add
```

A module pass sees the module and can traverse nested operations.

A function pass runs separately on each function.

Choose based on the transformation's natural scope.

For example:

```text
function-local optimization
    → function pass

whole-program/module transformation
    → module pass
```

Do not use a module pass merely because it is convenient if the transformation is inherently function-local.

---

# 53. Avoid Giant "Do Everything" Passes

A tempting design is:

```text
MyMegaPass
 ├── canonicalize
 ├── fuse
 ├── tile
 ├── bufferize
 ├── vectorize
 ├── lower GPU
 ├── lower LLVM
 └── generate hardware
```

This quickly becomes difficult to:

- test
- debug
- reorder
- reuse
- reason about
- compare experimentally

Prefer composable passes:

```text
MyCanonicalizePass
MyFusionPass
MyTilingPass
MyBufferizePass
MyVectorizePass
MyHardwareLoweringPass
```

Then construct pipelines from them.

Composable means separate responsibilities. Several pattern sets that serve one
contract are not several passes; see section 58.

---

# 54. When Direct IR Manipulation Is Appropriate

Patterns are not mandatory for every transformation.

Direct manipulation can be reasonable when:

- the transformation is inherently global
- complex control flow is being rebuilt
- a whole region/module is regenerated
- an analysis determines a coordinated rewrite
- a transformation is not naturally pattern-based

But direct mutation should still respect MLIR's IR and rewriter infrastructure where applicable.

The question is:

> Is this transformation naturally local and pattern-shaped?

If yes, use patterns.

If no, a dedicated pass algorithm may be clearer.

---

# 55. Pass Design Template

Before implementing a pass, write:

```text
PASS NAME:
    ...

SCOPE:
    Module / Function / Operation

PURPOSE:
    ...

INPUT DIALECTS:
    ...

OUTPUT DIALECTS:
    ...

INPUT INVARIANT:
    ...

OUTPUT INVARIANT:
    ...

ANALYSIS REQUIRED:
    ...

TRANSFORMATIONS:
    ...

PATTERN SETS AND PHASES:
    which sets, in which order, and why the order is needed

FILES:
    which file is the pass, which files are patterns

LEGALITY:
    ...

DEPENDENT DIALECTS:
    ...

OPTIONS:
    ...

FAILURE CONDITIONS:
    ...

PIPELINE POSITION:
    ...

TEST:
    ...
```

This is often enough to expose design mistakes before writing C++.

---

# 56. Complete Mental Model

Put everything together:

```text
                    COMPILER PIPELINE

Source / Model
      │
      ▼
┌───────────────┐
│   Pass        │
│               │
│   Analysis    │
│      ↓        │
│   Decision    │
│      ↓        │
│ Transformations│
│      ↓        │
│   Verification│
└───────┬───────┘
        │
        ▼
      IR
        │
        ▼
    Next Pass
```

And inside a transformation pass:

```text
PASS
 │
 ├── define scope
 ├── define input/output invariant
 ├── define legality
 ├── register patterns
 │      │
 │      ├── match
 │      ├── verify preconditions
 │      ├── create replacement
 │      └── replace/erase
 │
 └── verify pass contract
```

This is the relationship you should keep in your head:

> **IR is the program representation. A transformation changes that representation. A pattern is a reusable mechanism for expressing a transformation. A pass organizes analysis and/or transformations over a defined scope. A pipeline composes passes into a compiler.**

---

# 57. Practical Rule for Writing MLIR

When implementing something new, proceed in this order:

```text
1. What abstraction am I currently at?
2. What semantic information do I need?
3. What transformation am I trying to perform?
4. Should it be a pattern or a larger pass algorithm?
5. What is the pass scope?
6. What are the input/output invariants?
7. Is this a rewrite or dialect conversion?
8. What types/shapes/regions are involved?
9. What should be legal after the pass?
10. What should the next pass be able to see?
```

The last question is particularly important.

A pass is not just responsible for producing valid IR.

It should produce **the right IR for the next stage of compilation**.

That is the essence of good MLIR pipeline design.

---

# 58. Organizing a Pass: Files, Pattern Sets and Phases

Sections 40 and 41 say a pass orchestrates and patterns transform. This section
says where each lives, and what to do when one pass needs more than one set of
patterns.

## 58.1 One pass may apply several pattern sets

Group patterns by the kind of transformation they perform, not by the pass they
end up in. In a Linalg to FPGA conversion there are two kinds:

```text
composite patterns   N-to-1   a CHAIN of generics  ->  one operation
                              (softmax, layernorm, mask)
lowering patterns    1-to-1   one operation        ->  one operation
                              (matmul, transpose, gelu, elementwise, ...)
```

Each kind is a pattern set of its own: its own file, its own `populate...`
function and its own conversion target. The pass combines them.

## 58.2 File layout

```text
lib/Conversion/LinalgToFPGA/
├── LinalgToFPGA.cpp        the pass, orchestration, pipeline registration
├── CompositePatterns.cpp   composite-operation patterns  (+ their target)
├── LoweringPatterns.cpp    1-to-1 patterns               (+ their target)
├── Matchers.h              matching helpers shared by both pattern files
└── CMakeLists.txt
```

with these responsibilities:

```text
                 LinalgToFPGA pass
                        │
            ┌───────────┴───────────┐
            ▼                       ▼
    composite patterns      lowering patterns
            │                       │
            └───────────┬───────────┘
                        ▼
                  target dialect
```

The pass file:

- defines and registers the pass and the pipeline
- creates the `RewritePatternSet` and the `ConversionTarget` of each phase
- decides the order of the phases and says why

A pattern file:

- contains the predicates, the patterns and the target for its set
- exports `populate<Set>Patterns(RewritePatternSet &)` and
  `configure<Set>Target(ConversionTarget &)`
- defines no pass and has no `runOnOperation()`

Keep a set's target in the file of its patterns. The patterns' preconditions and
the target's legality must come from the same predicates, so that "legal to keep"
means exactly "the pattern would reject it". Putting both in one file keeps them
from drifting apart.

## 58.3 Make the number of passes explicit

Do not let a file name or a directory suggest a pass that does not exist.

```text
LinalgCompositesToFPGA.cpp + LinalgToFPGA.cpp      reads as two passes
CompositePatterns.cpp      + LinalgToFPGA.cpp      reads as one pass
```

The test is mechanical:

```cpp
// LinalgCompositesToFPGA.cpp
struct LinalgCompositesToFPGAPass ... { void runOnOperation() override; };
// LinalgToFPGA.cpp
struct LinalgToFPGAPass           ... { void runOnOperation() override; };
```

Two files that each define a `runOnOperation()` are two passes, whatever they
are called. This is fine when two passes are intended, and a mistake when they
are not. This is fine:

```cpp
// CompositePatterns.cpp
struct ConvertSoftmax : OpConversionPattern<linalg::GenericOp> { ... };

// LinalgToFPGA.cpp
struct ConvertLinalgToFPGA : ... {
  void runOnOperation() override { /* apply both sets */ }
};
```

Check it: `Passes.td` has exactly the `def`s you intend, and the tool's `--help`
lists exactly those passes.

## 58.4 One pass or two?

Section 53 asks for composable passes. What makes passes composable is separate
responsibilities, not separate files. Use ONE pass when the pattern sets serve
one contract:

- the same source and target level
- the same failure condition
- nobody would run one set without the other

Use SEPARATE passes when one of them makes sense on its own in a pipeline: a
different scope or options, a different position, or a use in another pipeline.

If the only reason for a second pass is that its patterns must run first, it is
a phase of the first pass (58.5), not a pass.

## 58.5 When the order of pattern sets matters, use phases

A pattern set that recognizes a chain must see the chain before another set
consumes its links. In one conversion it cannot be guaranteed: the framework
legalizes an operation's producers before the operation, so the patterns that
convert the LINKS fire before the pattern anchored on the LAST link is reached,
and the chain is gone.

Run the sets as separate phases, each with its own target, in the order the
information flows, and say why in the pass file:

```cpp
void runOnOperation() override {
  // Phase 1: chain recognizers, while the links are still generics.
  {
    ConversionTarget target(getContext());
    configureCompositeTarget(target);
    RewritePatternSet patterns(&getContext());
    populateCompositePatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
  // Phase 2: the 1-to-1 conversions.
  {
    ConversionTarget target(getContext());
    configureLoweringTarget(target);
    RewritePatternSet patterns(&getContext());
    populateLoweringPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
}
```

This is section 45 (order by information dependency) applied inside one pass.
The same rule holds for greedy application: a greedy driver may interleave
patterns in an order you do not control.

Three consequences:

1. **Test the order, and prove the test bites.** Write an input whose result
   differs when the order is wrong (a softmax comes out as one `softmax`, not as
   a `sub` and a `div`), and check it with the whole pass. Then break the code
   on purpose in both ways, phases swapped and both sets in one conversion, and
   confirm the test fails each time. A test that passes on the broken code
   proves nothing.
2. **Every phase visits every operation.** A conversion tries to fold each op it
   visits, including ops inside the bodies of ops it leaves alone, so an early
   phase can normalize IR that a later phase then matches (a compare gets its
   constant moved to the right-hand side, and the 1-to-1 pattern then accepts
   it). That is legitimate, but tests for the later set should say so, not
   assume the IR arrives untouched.
3. **A near-miss now meets the other phase.** An input that is not a composite
   is still handed to the 1-to-1 patterns. A lone division is not a softmax, and
   it becomes a division. Assert both facts.

## 58.6 One pattern per composite operation

A composite recognizer is anchored on the last operation of its chain and checks
the chain backwards. Give each composite operation its own pattern class and its
own `whyNot...` predicate: softmax, layernorm and mask are three patterns, not
one pattern with three branches. Each is then tested, mutation-tested and
extended on its own, and the target's legality asks each predicate in turn.

## 58.7 Restructuring is a pure move: prove it

Splitting a pass into files, or merging two passes into one, must not change what
the code does. Check it, do not assert it:

- the build and the whole test suite pass
- the output on a real, large input is byte-identical before and after
- the code lines of the old files (comments and blank lines removed) equal the
  code lines of the new files, apart from includes and namespace boilerplate

Commit the behavior change (merging passes) and the move (splitting files) as
separate commits, and build and test each one, so that every commit is a working
state and a reviewer can read the move as a move.
