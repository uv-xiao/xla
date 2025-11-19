# Chapter 6: Code Generation

Finally, we look at how HLO is translated to MLIR/LLVM.

## 1. Source Code Analysis

**File**: `xla/codegen/emitters/loop_kernel_emitter.cc`

This class handles the generation of element-wise kernels (like our `add` + `exp` fusion).

### Key Methods
*   `EmitKernelDefinition`: Creates the `mlir::ModuleOp` and populates it.
*   `EmitEntryFunction`: Generates the main function body, including the loop structure.

## 2. Hands-on Modification

We will add a custom attribute to the generated MLIR module.

### Step 1: Modify the Code
Open `xla/codegen/emitters/loop_kernel_emitter.cc`.
In `EmitKernelDefinition`:

```cpp
// ...
mlir::OwningOpRef<mlir::ModuleOp> module = llvm_ir::CreateMlirModuleOp(
    loc, absl::StrCat(fusion_.name(), "_kernel_module"));

// [NEW] Tutorial Modification
module->getOperation()->setAttr("xla.tutorial_tag", builder.getStringAttr("Hello from Docker!"));
// ...
```

### Step 2: Build with Docker
We use `fusion_to_mlir` for quick verification of emitters.

```bash
docker exec xla_build bazel build //xla/backends/gpu/codegen/tools:fusion_to_mlir
```

## 3. Verification

### Step 1: Create a Test Case
Create `test_loop.hlo`:
```hlo
HloModule test_loop
ENTRY %main {
  %p0 = f32[1024] parameter(0)
  %p1 = f32[1024] parameter(1)
  ROOT %add = f32[1024] add(%p0, %p1)
}
```

### Step 2: Run the Tool
```bash
docker exec xla_build ./bazel-bin/xla/backends/gpu/codegen/tools/fusion_to_mlir test_loop.hlo
```

### Step 3: Check Output
Look for `xla.tutorial_tag = "Hello from Docker!"` in the output MLIR.
