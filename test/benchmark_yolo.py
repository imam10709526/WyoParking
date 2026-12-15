import time
import torch
import numpy as np
from ultralytics import YOLO

# Configuration
MODEL = "yolo26m.pt"
RESOLUTION = 1280
ITERATIONS = 100
WARMUP = 10
DEVICE = 0

# Check GPU availability
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

# Load model
model = YOLO(MODEL)
model.to(f"cuda:{DEVICE}")

# Generate a synthetic RGB frame
frame = np.random.randint(
    0, 256,
    (RESOLUTION, RESOLUTION, 3),
    dtype=np.uint8
)

# GPU warm-up
print("Warming up GPU...")

for _ in range(WARMUP):
    model.predict(
        frame,
        imgsz=RESOLUTION,
        device=DEVICE,
        verbose=False
    )

torch.cuda.synchronize()

# Benchmark
processing_times = []

print("\nStarting benchmark...\n")

for i in range(ITERATIONS):

    torch.cuda.synchronize()
    start = time.perf_counter()

    results = model.predict(
        frame,
        imgsz=RESOLUTION,
        device=DEVICE,
        verbose=False
    )

    torch.cuda.synchronize()
    end = time.perf_counter()

    elapsed = end - start
    processing_times.append(elapsed)

    print(f"Iteration {i + 1:03d}: {elapsed * 1000:.2f} ms")

# Compute statistics
average_time = np.mean(processing_times)
std_time = np.std(processing_times)
fps = 1 / average_time

# Report
print("\n========== BENCHMARK RESULTS ==========")
print(f"Model:             {MODEL}")
print(f"GPU:               {torch.cuda.get_device_name(DEVICE)}")
print(f"Resolution:        {RESOLUTION} x {RESOLUTION}")
print(f"Iterations:        {ITERATIONS}")
print(f"Average time:      {average_time * 1000:.2f} ms")
print(f"Standard deviation:{std_time * 1000: .2f} ms")
print(f"Minimum time:      {min(processing_times) * 1000:.2f} ms")
print(f"Maximum time:      {max(processing_times) * 1000:.2f} ms")
print(f"Equivalent FPS:    {fps:.2f}")
print("=======================================")
