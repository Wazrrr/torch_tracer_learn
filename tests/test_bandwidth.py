import torch
import time

device = "cuda"

# Slower - pageable memory
ten_pageable = torch.randn(16*1024**3//4, dtype=torch.float32)  # 16GB
start_time_pageable = time.time()
ten_pageable = ten_pageable.to(device, non_blocking=False)
duration_time_pageable = time.time() - start_time_pageable
print(f"Time taken (pageable): {duration_time_pageable}s")
print(f"Pratical PCIe bandwidth (pageable) is {16 / duration_time_pageable} GB/s")


# Faster - pinned memory
ten_pinned = torch.randn(16*1024**3//4, dtype=torch.float32).pin_memory()
start_time_pinned = time.time()
ten_pinned = ten_pinned.to(device, non_blocking=False)
duration_time_pinned = time.time() - start_time_pinned
print("Time taken (pinned):", duration_time_pinned)
print(f"Pratical PCIe bandwidth (pinned) is {16 / duration_time_pinned} GB/s")
