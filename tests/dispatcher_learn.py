import torch

# 1. Trace dispatcher calls using python_dispatch
class DispatchTracer(torch.overrides.TorchFunctionMode):
    def __init__(self, verbose=False):
        self.calls = []
        self.verbose = verbose
    
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        
        # Get dispatch key information
        dispatch_info = self._get_dispatch_info(args)
        
        # Record the call
        call_record = {
            'function': func,
            'function_name': getattr(func, '__name__', str(func)),
            'dispatch_keys': dispatch_info['dispatch_keys'],
            'tensor_devices': dispatch_info['devices'],
            'tensor_dtypes': dispatch_info['dtypes'],
            'kernel_selected': None  # We'll try to determine this
        }
        
        if self.verbose:
            print(f"\n🔄 Dispatching: {call_record['function_name']}")
            print(f"   Dispatch keys: {dispatch_info['dispatch_keys']}")
            print(f"   Devices: {dispatch_info['devices']}")
            print(f"   Dtypes: {dispatch_info['dtypes']}")
        
        # Call the original function
        result = func(*args, **kwargs)
        
        self.calls.append(call_record)
        return result
    
    def _get_dispatch_info(self, args):
        dispatch_keys = set()
        devices = set()
        dtypes = set()
        
        def extract_tensor_info(obj):
            if isinstance(obj, torch.Tensor):
                # Get dispatch key - this is PyTorch internal
                try:
                    # The dispatch key determines which kernel to use
                    key = obj.device.type
                    if obj.requires_grad:
                        key += "_autograd"
                    dispatch_keys.add(key)
                except:
                    dispatch_keys.add("unknown")
                
                devices.add(str(obj.device))
                dtypes.add(str(obj.dtype))
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    extract_tensor_info(item)
        
        for arg in args:
            extract_tensor_info(arg)
        
        return {
            'dispatch_keys': list(dispatch_keys),
            'devices': list(devices),
            'dtypes': list(dtypes)
        }

# 2. More detailed dispatcher tracing using lower-level hooks
class DetailedDispatchTracer:
    def __init__(self):
        self.trace_log = []
        self.original_dispatch = None
    
    def start_tracing(self):
        # This is a simplified version - real implementation would need
        # to hook into PyTorch's C++ dispatcher
        print("Starting detailed dispatch tracing...")
        print("Note: This would require deeper C++ integration in a real implementation")
    
    def trace_kernel_selection(self, op_name, tensor_inputs):
        """Simulate kernel selection logic"""
        kernels_available = []
        selected_kernel = None
        
        # Determine available kernels based on input properties
        for tensor in tensor_inputs:
            device_type = tensor.device.type
            dtype = tensor.dtype
            
            # Simulate kernel availability check
            if device_type == 'cpu':
                kernels_available.append(f"cpu_{op_name}_kernel")
                if dtype == torch.float32:
                    kernels_available.append(f"cpu_{op_name}_float32_optimized")
                elif dtype == torch.float16:
                    kernels_available.append(f"cpu_{op_name}_float16_kernel")
            elif device_type == 'cuda':
                kernels_available.append(f"cuda_{op_name}_kernel")
                kernels_available.append(f"cudnn_{op_name}_kernel")
                if hasattr(torch.backends, 'cudnn') and torch.backends.cudnn.enabled:
                    kernels_available.append(f"cudnn_{op_name}_optimized")
        
        # Select the "best" kernel (simplified logic)
        if kernels_available:
            selected_kernel = kernels_available[-1]  # Pick the most optimized one
        
        return {
            'available_kernels': kernels_available,
            'selected_kernel': selected_kernel
        }

# 3. Hook for automatic data movement
class AutoDataMovementHook:
    def __init__(self, target_device='cuda'):
        self.target_device = target_device
        self.movement_log = []
    
    def __call__(self, tensor):
        """Hook function that gets called on tensor operations"""
        if tensor.device.type != self.target_device and torch.cuda.is_available():
            print(f"🚀 Auto-moving tensor from {tensor.device} to {self.target_device}")
            moved_tensor = tensor.to(self.target_device)
            
            self.movement_log.append({
                'original_device': str(tensor.device),
                'target_device': self.target_device,
                'tensor_shape': tuple(tensor.shape),
                'tensor_dtype': str(tensor.dtype)
            })
            
            return moved_tensor
        return tensor

# 4. Advanced tensor lifecycle with hooks
class AdvancedTensorTracer(torch.overrides.TorchFunctionMode):
    def __init__(self, auto_move_device=None):
        self.operations = []
        self.auto_move_device = auto_move_device
        self.movement_hook = AutoDataMovementHook(auto_move_device) if auto_move_device else None
    
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        
        # Trace the operation
        op_trace = {
            'function': func.__name__,
            'pre_movement': self._get_tensor_locations(args),
            'dispatch_analysis': self._analyze_dispatch(func, args)
        }
        # Pre-process: Apply auto-movement hooks if needed
        if self.movement_hook:
            args = self._apply_movement_hooks(args)

        # Execute the operation
        result = func(*args, **kwargs)
        
        # Post-process: Record results
        op_trace['post_execution'] = self._get_tensor_locations([result] if isinstance(result, torch.Tensor) else [])
        
        self.operations.append(op_trace)
        return result
    
    def _apply_movement_hooks(self, args):
        """Apply data movement hooks to arguments"""
        def move_if_tensor(obj):
            if isinstance(obj, torch.Tensor):
                return self.movement_hook(obj)
            elif isinstance(obj, (list, tuple)):
                return type(obj)(move_if_tensor(item) for item in obj)
            return obj
        
        return tuple(move_if_tensor(arg) for arg in args)
    
    def _get_tensor_locations(self, objects):
        locations = []
        for obj in objects:
            if isinstance(obj, torch.Tensor):
                locations.append({
                    'device': str(obj.device),
                    'dtype': str(obj.dtype),
                    'shape': tuple(obj.shape)
                })
        return locations
    
    def _analyze_dispatch(self, func, args):
        """Analyze which dispatch path will be taken"""
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        if not tensor_args:
            return {'analysis': 'no_tensors'}
        
        # Determine dispatch key
        primary_device = tensor_args[0].device.type
        has_autograd = any(t.requires_grad for t in tensor_args)
        mixed_devices = len(set(t.device.type for t in tensor_args)) > 1
        
        return {
            'primary_device': primary_device,
            'has_autograd': has_autograd,
            'mixed_devices': mixed_devices,
            'likely_dispatch_key': f"{primary_device}{'_autograd' if has_autograd else ''}"
        }
    
    def print_summary(self):
        print("\n=== Advanced Tensor Lifecycle Summary ===")
        for i, op in enumerate(self.operations):
            print(f"\nOperation {i}: {op['function']}")
            print(f"  Dispatch: {op['dispatch_analysis']}")
            if op['pre_movement']:
                print(f"  Pre-movement tensors: {len(op['pre_movement'])}")
                for tensor_info in op['pre_movement']:
                    print(f"    {tensor_info}")

# Example usage
def demonstrate_advanced_tracing():
    print("=== Advanced Dispatcher and Lifecycle Tracing ===")
    
    # Basic dispatch tracing
    dispatch_tracer = DispatchTracer(verbose=True)
    
    with dispatch_tracer:
        x = torch.randn(100, 100)
        y = torch.randn(100, 100)
        z = torch.mm(x, y)
        w = z.relu()
    
    print(f"\nCaptured {len(dispatch_tracer.calls)} dispatch calls")
    
    # Advanced tracing with auto-movement
    if torch.cuda.is_available():
        print("\n=== Testing Auto-Movement ===")
        advanced_tracer = AdvancedTensorTracer(auto_move_device='cuda')
        
        with advanced_tracer:
            # Start with CPU tensors
            a = torch.randn(50, 50)  # CPU
            b = torch.randn(50, 50)  # CPU
            
            # These should be auto-moved to GPU
            c = torch.mm(a, b)
            d = c.sum()
        
        advanced_tracer.print_summary()
        
        if advanced_tracer.movement_hook:
            print(f"\nAuto-movements performed: {len(advanced_tracer.movement_hook.movement_log)}")
            for movement in advanced_tracer.movement_hook.movement_log:
                print(f"  {movement}")

if __name__ == "__main__":
    demonstrate_advanced_tracing()