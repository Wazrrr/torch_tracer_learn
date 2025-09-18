import torch
import logging

# Enable detailed logging
torch._C._set_print_dispatch_table(True)
torch._C._dispatch_call_debug_enabled(True)
import torch.utils._python_dispatch as python_dispatch
from torch.overrides import TorchFunctionMode
import functools

# 1. Basic tensor creation tracing
def trace_tensor_creation():
    print("=== Tensor Creation Tracing ===")
    
    # Create different types of tensors
    tensors = [
        torch.randn(3, 4),                    # CPU tensor
        torch.randn(3, 4, device='cuda') if torch.cuda.is_available() else torch.randn(3, 4),  # GPU tensor
        torch.randn(3, 4, dtype=torch.float16),  # Different dtype
    ]
    
    for i, tensor in enumerate(tensors):
        print(f"\nTensor {i}:")
        print(f"  Device: {tensor.device}")
        print(f"  Backend: {tensor.device.type}")
        print(f"  Dtype: {tensor.dtype}")
        print(f"  Layout: {tensor.layout}")
        print(f"  Storage: {type(tensor.untyped_storage())}")
        print(f"  Storage device: {tensor.untyped_storage().device}")
        print(f"  Requires grad: {tensor.requires_grad}")
        print(f"  Is leaf: {tensor.is_leaf}")

# 2. Tracing backend dispatch
class BackendTracer:
    def __init__(self):
        self.calls = []
    
    def trace_call(self, func_name, *args, **kwargs):
        # Extract tensor info from arguments
        tensor_info = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor_info.append({
                    'device': str(arg.device),
                    'dtype': str(arg.dtype),
                    'shape': tuple(arg.shape),
                    'backend': arg.device.type
                })
        
        call_info = {
            'function': func_name,
            'tensors': tensor_info,
            'num_tensors': len(tensor_info)
        }
        self.calls.append(call_info)
        return call_info

# 3. Hook into tensor operations using TorchFunctionMode
class TensorLifecycleTracer(TorchFunctionMode):
    def __init__(self):
        self.operations = []
        self.tensor_count = 0
    
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        
        # Extract input tensor information
        input_tensors = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                input_tensors.append({
                    'id': id(arg),
                    'device': str(arg.device),
                    'dtype': str(arg.dtype),
                    'shape': tuple(arg.shape),
                    'requires_grad': arg.requires_grad
                })
        
        # Call the original function
        result = func(*args, **kwargs)
        
        # Extract output tensor information
        output_tensors = []
        if isinstance(result, torch.Tensor):
            output_tensors.append({
                'id': id(result),
                'device': str(result.device),
                'dtype': str(result.dtype),
                'shape': tuple(result.shape),
                'requires_grad': result.requires_grad
            })
        elif isinstance(result, (list, tuple)):
            for item in result:
                if isinstance(item, torch.Tensor):
                    output_tensors.append({
                        'id': id(item),
                        'device': str(item.device),
                        'dtype': str(item.dtype),
                        'shape': tuple(item.shape),
                        'requires_grad': item.requires_grad
                    })
        
        # Record the operation
        op_info = {
            'function': func.__name__,
            'module': func.__module__ if hasattr(func, '__module__') else 'unknown',
            'inputs': input_tensors,
            'outputs': output_tensors,
            'backend_change': self._detect_backend_change(input_tensors, output_tensors)
        }
        self.operations.append(op_info)
        
        return result
    
    def _detect_backend_change(self, inputs, outputs):
        """Detect if there's a backend/device change between inputs and outputs"""
        input_devices = {tensor['device'] for tensor in inputs}
        output_devices = {tensor['device'] for tensor in outputs}
        
        if input_devices and output_devices and input_devices != output_devices:
            return {
                'from': list(input_devices),
                'to': list(output_devices)
            }
        return None
    
    def print_trace(self):
        print("\n=== Tensor Lifecycle Trace ===")
        for i, op in enumerate(self.operations):
            print(f"\nOperation {i}: {op['function']}")
            print(f"  Module: {op['module']}")
            
            if op['inputs']:
                print("  Inputs:")
                for inp in op['inputs']:
                    print(f"    Tensor(id={inp['id']}, device={inp['device']}, "
                          f"dtype={inp['dtype']}, shape={inp['shape']})")
            
            if op['outputs']:
                print("  Outputs:")
                for out in op['outputs']:
                    print(f"    Tensor(id={out['id']}, device={out['device']}, "
                          f"dtype={out['dtype']}, shape={out['shape']})")
            
            if op['backend_change']:
                print(f"  ⚠️  Backend change detected: {op['backend_change']}")

# Example usage
def demonstrate_lifecycle_tracing():
    print("=== Demonstrating Tensor Lifecycle Tracing ===")
    
    # First, basic tensor info
    trace_tensor_creation()
    
    # Now trace operations
    tracer = TensorLifecycleTracer()
    
    with tracer:
        # Create some tensors
        x = torch.randn(3, 4)
        y = torch.randn(4, 5)
        
        # Perform operations
        z = torch.mm(x, y)  # Matrix multiplication
        w = z + 1.0         # Addition
        result = w.sum()    # Reduction
        
        # If CUDA is available, demonstrate device transfer
        if torch.cuda.is_available():
            x_gpu = x.cuda()    # Move to GPU
            y_gpu = y.cuda()
            z_gpu = torch.mm(x_gpu, y_gpu)
            result_cpu = z_gpu.cpu()  # Move back to CPU
    
    tracer.print_trace()

if __name__ == "__main__":
    demonstrate_lifecycle_tracing()