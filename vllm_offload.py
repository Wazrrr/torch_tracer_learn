from vllm import LLM
import time
import torch
import numpy as np
import nvtx

llm = LLM("unsloth/Llama-3.1-8B-Instruct",
            enable_sleep_mode=True,
            dtype=torch.float16,)

num_iterations = 5
level = 1

# Check data types
print(f"llm type: {type(llm)}")
print(f"num_iterations type: {type(num_iterations)}")
print(f"level type: {type(level)}")

"""Test sleep operation performance"""
print(f"\nTesting sleep performance (level={level}, iterations={num_iterations})...")

sleep_times = []
wake_up_times = []

for i in range(num_iterations):

    # Measure sleep time
    start_time = time.time()
    with nvtx.annotate("vllm sleep"):
        llm.sleep(level=level)
    sleep_time = time.time() - start_time

    sleep_times.append(sleep_time)

    # Ensure model is awake
    with nvtx.annotate("vllm wake up"):
        start_time_wake_up = time.time()
        llm.wake_up()
        duration_time_wake_up = time.time() - start_time_wake_up

    wake_up_times.append(duration_time_wake_up)

    print(f"  Iteration {i+1}: {sleep_time:.2f} seconds")
    print(f"bandwidth (wake up): {16 / duration_time_wake_up} GB/s")
    time.sleep(1)  # Brief pause between iterations

avg_sleep_time = np.mean(sleep_times)
std_sleep_time = np.std(sleep_times)

avg_wake_up_time = np.mean(wake_up_times)
print(f"Average Bandwidth (wake up): {16 / avg_wake_up_time} GB/s")

print(f"Average sleep time: {avg_sleep_time:.2f} ± {std_sleep_time:.2f} seconds")