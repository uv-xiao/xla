# Chapter 3: The Optimization Pipeline

In this chapter, we dive into the source code of a key optimization pass: `AlgebraicSimplifier`.

## 1. Source Code Analysis

**File**: `xla/hlo/transforms/simplifiers/algebraic_simplifier.cc`

The `AlgebraicSimplifier` is a `HloModulePass`. Its core logic is in `AlgebraicSimplifierVisitor`, which traverses the HLO graph.

### Key Methods
*   `Run`: The entry point. It accepts an `HloComputation` and starts the traversal.
*   `HandleAdd`: Simplifies addition (e.g., `x + 0`).
*   `HandleMultiply`: Simplifies multiplication (e.g., `x * 1`).

**Snippet (HandleAdd)**:
```cpp
// xla/hlo/transforms/simplifiers/algebraic_simplifier.cc

absl::Status AlgebraicSimplifierVisitor::HandleAdd(HloInstruction* add) {
  // ...
  // X + 0 => X
  if (IsAll(rhs, 0) && ReplaceInstructionIfSameShape(add, lhs)) {
    return absl::OkStatus();
  }
  // ...
}
```

## 2. Hands-on Modification

Let's modify the code to log whenever an addition is simplified.

### Step 1: Modify the Code
Open `xla/hlo/transforms/simplifiers/algebraic_simplifier.cc`.
Find `HandleAdd` (search for `AlgebraicSimplifierVisitor::HandleAdd`).

Add a log message inside the simplification block:

```cpp
  // X + 0 => X
  if (IsAll(rhs, 0) && ReplaceInstructionIfSameShape(add, lhs)) {
    LOG(INFO) << "TUTORIAL: Simplified X + 0 => X for instruction: " << add->name(); // [NEW]
    return absl::OkStatus();
  }
```

### Step 2: Build with Docker
We need to rebuild `hlo-opt` to pick up the changes.

```bash
docker exec xla_build bazel build //xla/tools:hlo-opt
```

## 3. Verification

### Step 1: Create a Test Case
Create `test_add.hlo`:
```hlo
HloModule test_add
ENTRY main {
  %p0 = f32[] parameter(0)
  %c0 = f32[] constant(0)
  ROOT %add = f32[] add(%p0, %c0)
}
```

### Step 2: Run the Pass
Run `hlo-opt` inside the container.

```bash
docker exec xla_build ./bazel-bin/xla/tools/hlo-opt --passes=algsimp test_add.hlo
```

### Step 3: Check Output
You should see your log message in the stderr output:
```
I... ... algebraic_simplifier.cc:...] TUTORIAL: Simplified X + 0 => X for instruction: add
```

This confirms that your modification to the optimization pass is working!
