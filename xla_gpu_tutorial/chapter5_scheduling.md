# Chapter 5: Scheduling

Scheduling determines the execution order to manage memory and hide latency.

## 1. Source Code Analysis

**File**: `xla/service/gpu/gpu_latency_hiding_scheduler.cc`

This scheduler tries to overlap compute and communication.

### Key Components
*   `GpuLatencyHidingScheduler::Schedule`: The entry point.
*   `ScheduleGraph`: The core logic that iterates through instructions and picks the next one to schedule.

## 2. Hands-on Modification

Let's log the order in which instructions are scheduled.

### Step 1: Modify the Code
Open `xla/service/gpu/gpu_latency_hiding_scheduler.cc`.
Find the loop where instructions are added to the schedule (often pushing to a `sequence` or `schedule` vector).

```cpp
// Inside the scheduling loop
LOG(INFO) << "TUTORIAL: Scheduled instruction: " << instruction->name(); // [NEW]
```

### Step 2: Build with Docker
```bash
docker exec xla_build bazel build //xla/tools:run_hlo_module
```

## 3. Verification

### Step 1: Use Previous Test Case
Reuse `test_fusion.hlo`.

### Step 2: Run the Pipeline
```bash
docker exec xla_build ./bazel-bin/xla/tools/run_hlo_module \
  --platform=CUDA \
  --xla_dump_to=./dump \
  test_fusion.hlo
```

### Step 3: Check Output
The logs will show the linear order of execution chosen by the scheduler.
