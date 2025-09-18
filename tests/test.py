# import torch

# # Method 1: Through torch.ops.aten
# print("Available aten operators:")
# aten_ops = dir(torch.ops.aten)
# print(f"Total aten ops: {len(aten_ops)}")
# print("First 20:", aten_ops[:20])


# # Look at specific operators
# operators_to_check = [
#     "torch::add",
#     "aten::mm", 
#     "aten::conv2d",
#     "aten::relu",
#     "aten::linear",
#     "aten::matmul"
# ]

# for op_name in operators_to_check:
#     try:
#         dispatch_info = torch._C._dispatch_dump_table(op_name)
#         print(f"\n=== {op_name} ===")
#         print(dispatch_info)
#     except Exception as e:
#         print(f"Failed to get info for {op_name}: {e}")

import torch
import torch.nn as nn

class TimingAnalysisHook:
    def __init__(self, name):
        self.name = name
        
    def __call__(self, module, input, output):
        print(f"🪝 Hook '{self.name}' executing")
        print(f"   Can access output data: {output.mean().item():.4f}")  # This works!
        print(f"   Output is fully computed: ✅")

# Let's trace the exact execution order
class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        
    def forward(self, x):
        print("1️⃣ Entering CustomLinear.forward()")
        
        print("2️⃣ About to call linear layer (kernel execution)")
        result = self.linear(x)  # <-- Kernel executes HERE
        print("3️⃣ Linear layer completed, result computed")
        
        print("4️⃣ About to return from forward()")
        return result
        # 5️⃣ Hook executes AFTER this return (but before caller gets result)

model = CustomLinear(10, 5)
hook = model.register_forward_hook(TimingAnalysisHook("test_hook"))

print("🚀 Starting forward pass")
x = torch.randn(3, 10)
output = model(x)
print("6️⃣ Caller receives final output")

hook.remove()