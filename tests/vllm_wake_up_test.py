import torch
from torch_learn.tests.utils import fork_new_process_for_each_test
from vllm.device_allocator.cumem import CuMemAllocator


@fork_new_process_for_each_test
def main():
    allocator = CuMemAllocator.get_instance()
    with allocator.use_memory_pool():
        weight = torch.eye(1024, device='cuda')
    with allocator.use_memory_pool(tag="discard"):
        cache = torch.empty(1024, 1024, device='cuda')

    def model(x):
        out = x @ weight
        cache[:out.size(0)].copy_(out)
        return out + 1

    x = torch.empty(128, 1024, device='cuda')

    # warmup
    model(x)

    # capture cudagraph
    model_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(model_graph):
        y = model(x)

    free_bytes = torch.cuda.mem_get_info()[0]
    print(f"free_bytes: {free_bytes}")
    allocator.sleep()
    free_bytes_after_sleep = torch.cuda.mem_get_info()[0]
    print(f"free_bytes_after_sleep: {free_bytes_after_sleep}")
    assert free_bytes_after_sleep > free_bytes
    allocator.wake_up()
    free_bytes_after_wake_up = torch.cuda.mem_get_info()[0]
    print(f"free_bytes_after_wake_up: {free_bytes_after_wake_up}")
    assert free_bytes_after_wake_up < free_bytes_after_sleep

    # after waking up, the content in the weight tensor
    # should be restored, but the content in the cache tensor
    # should be discarded

    # this operation is also compatible with cudagraph

    x.random_()
    model_graph.replay()

    # cache content is as expected
    assert torch.allclose(x, cache[:x.size(0)])

    # output content is as expected
    assert torch.allclose(y, x + 1)

if __name__ == "__main__":
    main()