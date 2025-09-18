import weakref
import torch
from torch.overrides import TorchFunctionMode

# 3. Hook for automatic data movement
class AutoDataMovementHook:
    def __init__(self, target_device='cuda'):
        self.target_device = target_device
        self.movement_log = []
    
    def __call__(self, tensor, param_by_ids):
        """Hook function that gets called on tensor operations"""
        if tensor.device.type != self.target_device and torch.cuda.is_available():
            print(f"🚀 Auto-moving tensor from {tensor.device} to {self.target_device}")
            moved_tensor = tensor.to(self.target_device)
            param_by_ids[id(tensor)].data = moved_tensor
            self.movement_log.append({
                'original_device': str(tensor.device),
                'target_device': self.target_device,
                'tensor_shape': tuple(tensor.shape),
                'tensor_dtype': str(tensor.dtype)
            })
            
            return moved_tensor
        return tensor

class TensorLifecycleTracer(TorchFunctionMode):
    def __init__(self, target_device="cuda", offload_device="cpu",
                 nbytes_threshold=(1 << 20), param_by_id=None):
        # self.operations = []
        self.auto_move_device = target_device
        self.auto_offload_cpu = offload_device
        self.param_by_id = param_by_id
        self.movement_hook = AutoDataMovementHook(self.auto_move_device)

        # New config/state
        self.nbytes_threshold = nbytes_threshold
        self._pending_offloads = {}   # id(tensor) -> weakref
        self._offloaded_log = []      # records of offloads
        self.offload_times = 0
    
    def __torch_function__(self, func, types, args=(), kwargs=None):
        # print("Func Name: ", func.__name__)
        if kwargs is None:
            kwargs = {}

        self._mark_weights_for_deferred_offload(args, kwargs)

        # Pre-process: Apply auto-movement hooks if needed
        if self.movement_hook:
            args, kwargs = self._apply_movement_hooks(args, kwargs, self.param_by_id)

        # free, total = torch.cuda.mem_get_info(device=0)      # bytes
        # used = total - free
        # assert float(used)/1e9 < 30.0, "GPU memory usage exceeded 30GB"
        # Call the original function
        result = func(*args, **kwargs)

        # Post: offload the originally-recorded big inputs
        # self._offload_recorded_inputs()

        # Record the operation
        # op_info = {
        #     'function': func.__name__,
        #     'module': func.__module__ if hasattr(func, '__module__') else 'unknown',
        #     "used_GPU_memory": float(used)/1e9,
        # }
        # self.operations.append(op_info)
        
        return result
    
    def _iter_tensors(self, obj):
        if isinstance(obj, torch.Tensor):
            yield obj
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                yield from self._iter_tensors(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                yield from self._iter_tensors(x)

    def _mark_weights_for_deferred_offload(self, args, kwargs):
        for t in self._iter_tensors((args, kwargs)):
            if not isinstance(t, torch.Tensor) or id(t) not in self.param_by_id:
                continue
            # Only mark for offload if it meets your criteria
            try:
                nbytes = t.untyped_storage().nbytes()
            except AttributeError:
                raise RuntimeError("Unable to determine tensor size")
            
            self._pending_offloads[id(t)] = weakref.ref(t)

    def _apply_movement_hooks(self, args, kwargs, param_by_ids):
        """Apply data movement hooks to arguments"""
        def move_if_tensor(obj):
            if isinstance(obj, torch.Tensor):
                if id(obj) in self.param_by_id:
                    return self.movement_hook(obj, param_by_ids)
            elif isinstance(obj, (list, tuple)):
                return type(obj)(move_if_tensor(item) for item in obj)
            return obj
        
        def move_if_tensor_kwargs(obj):
            if isinstance(obj, dict):
                return {k: move_if_tensor(v) for k, v in obj.items()}
            raise TypeError(f"Unsupported type for kwargs: {type(obj)}")

        # return args, move_if_tensor_kwargs(kwargs)
        return tuple(move_if_tensor(arg) for arg in args), move_if_tensor_kwargs(kwargs)

    def _offload_recorded_inputs(self):
        if not self._pending_offloads:
            return

        to_remove = []
        for tid, wref in list(self._pending_offloads.items()):
            t = wref()
            if t is None:
                to_remove.append(tid)
                continue

            # Still big & on CUDA? Offload now.
            try:
                nbytes = t.untyped_storage().nbytes()
            except AttributeError:
                raise RuntimeError("Unable to determine tensor size")

            if t.device.type == 'cuda':

                cpu_t = t.detach().to('cpu', copy=True)
                # Swap storage into the same Python object
                t.data = cpu_t
                self.offload_times += 1
                self._offloaded_log.append({
                    'id': tid,
                    'old_device': 'cuda',
                    'new_device': 'cpu',
                    'shape': tuple(t.shape),
                    'dtype': str(t.dtype),
                    'nbytes': nbytes
                })
                to_remove.append(tid)

        # Clean up the registry
        for tid in to_remove:
            self._pending_offloads.pop(tid, None)

    def print_trace(self):
        print("\n=== Tensor Lifecycle Trace ===")
        # maximum_usage_gpu = 0.0
        # for i, op in enumerate(self.operations):
        #     # print(f"\nOperation {i}: {op['function']}")
        #     # print(f"  Module: {op['module']}")

        #     # print(f"  Used GPU memory: {op['used_GPU_memory']} GB")
        #     if op['used_GPU_memory'] > maximum_usage_gpu:
        #         maximum_usage_gpu = op['used_GPU_memory']

        # print(f"\nMaximum GPU memory used during operations: {maximum_usage_gpu} GB")
        print("Num of Pending Offloads: ", len(self._pending_offloads))
        print("Num of Offloading: ", len(self._offloaded_log))
        print("Num of Offloading: ", self.offload_times)