# Chapter 4: Fusion

Fusion is the most critical optimization for GPU performance. We will look at `PriorityFusion`, the default fusion pass for GPUs.

## 1. Source Code Analysis

**File**: `xla/service/gpu/transforms/priority_fusion.cc`

`PriorityFusion` uses a cost model to decide which instructions to fuse. It maintains a priority queue of "fusion candidates" (edges in the graph).

### Key Components
*   `PriorityFusion::Run`: The main loop. It populates the priority queue and repeatedly fuses the best candidate.
*   `CalculateProducerConsumerFusionScore`: Calculates the "benefit" of fusing a producer into a consumer.
*   `Fuse`: Performs the actual fusion (modifying the HLO graph).

## 2. Hands-on Modification

Let's modify the code to see which instructions are being considered for fusion.

### Step 1: Modify the Code
Open `xla/service/gpu/transforms/priority_fusion.cc`.
Find the `Fuse` method (or where the fusion actually happens, often inside `Run` loop).

Search for `fusion_queue.pop()`. This is where the best candidate is selected.

```cpp
// Inside PriorityFusion::Run (conceptually)

// ...
auto best_candidate = fusion_queue.pop();
LOG(INFO) << "TUTORIAL: Fusing " << best_candidate.producer->name() 
          << " into " << best_candidate.consumer->name(); // [NEW]
// ...
```
*Note: The actual code might use `GetNextFusionCandidate`. Look for where `FuseInstruction` is called.*

### Step 2: Build with Docker
Rebuild `run_hlo_module` (since fusion is part of the standard pipeline).

```bash
docker exec xla_build bazel build //xla/tools:run_hlo_module
```

## 3. Verification

### Step 1: Create a Test Case
Create `test_fusion.hlo`:
```hlo
HloModule test_fusion
ENTRY main {
  %p0 = f32[1024] parameter(0)
  %p1 = f32[1024] parameter(1)
  %add = f32[1024] add(%p0, %p1)
  ROOT %exp = f32[1024] exponential(%add)
}
```
Here, `add` should be fused into `exponential`.

### Step 2: Run the Pipeline
Run `run_hlo_module` in Docker.

```bash
docker exec xla_build ./bazel-bin/xla/tools/run_hlo_module \
  --platform=CUDA \
  --xla_dump_to=./dump \
  test_fusion.hlo
```

### Step 3: Check Output
Check the logs for your "TUTORIAL" message. You should see:
```
TUTORIAL: Fusing add into exp
```
