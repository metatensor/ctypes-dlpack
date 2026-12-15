import numpy as np
import pytest
import torch

from ctypes_dlpack import DLDeviceType, DLPackArray, array_as_dlpack


cp = pytest.importorskip("cupy")

try:
    _ = cp.cuda.Device(0).compute_capability
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA is not available", allow_module_level=True)


def cupy_producer(array, streams, producer_stream=cp.cuda.Stream.null):
    """
    Producer for ``DLPackArray.from_producer``, forwarding everything to the
    ``__dlpack__`` of ``array`` and recording the streams it was called with.

    ``producer_stream`` is the stream on which ``array`` was produced. CuPy (like torch)
    does not track the stream used to produce an array, and orders the work on its
    *current* stream before the consumer stream, so the producer must make
    ``producer_stream`` the current stream when calling ``__dlpack__``.
    """

    def producer(*, stream, max_version, dl_device):
        streams.append(stream)
        with producer_stream:
            return array_as_dlpack(
                array, stream=stream, max_version=max_version, dl_device=dl_device
            )

    return producer


def test_cupy_to_ctypes():
    array = cp.random.rand(23, 6, 48)

    ptr = array_as_dlpack(array, max_version=(1, 0))
    assert ptr.contents.dl_tensor.device.device_type == DLDeviceType.kDLCUDA

    # data exported with `stream=None` is ordered on the legacy default stream, which
    # is also the one used by the consumers here, so no synchronization is needed
    result = cp.from_dlpack(DLPackArray(ptr))
    assert result.data.ptr == array.data.ptr
    assert cp.array_equal(result, array)

    ptr = array_as_dlpack(array, max_version=(1, 0))
    result = torch.from_dlpack(DLPackArray(ptr))
    assert result.device.type == "cuda"
    assert result.data_ptr() == array.data.ptr
    assert np.all(result.cpu().numpy() == array.get())


def test_cupy_legacy_consumer():
    array = cp.random.rand(23, 6, 48)
    ptr = array_as_dlpack(array, max_version=(1, 0))

    # consumer using the unversioned protocol
    capsule = DLPackArray(ptr).__dlpack__(stream=1)
    result = torch.utils.dlpack.from_dlpack(capsule)
    assert np.all(result.cpu().numpy() == array.get())


@pytest.mark.parametrize("non_blocking", [False, True])
def test_cupy_consumer_side_stream(non_blocking):
    array = cp.random.rand(23, 6, 48)
    ptr = array_as_dlpack(array, max_version=(1, 0))

    if non_blocking:
        # data exported with `stream=None` is only ordered on the legacy default
        # stream. Blocking streams wait for it implicitly, but non-blocking streams do
        # not, so the work producing the data must be finished before using it there.
        cp.cuda.Device().synchronize()

    with cp.cuda.Stream(non_blocking=non_blocking):
        result = cp.from_dlpack(DLPackArray(ptr))
        assert cp.array_equal(result, array)


def test_cupy_producer():
    array = cp.random.rand(23, 6, 48)
    streams = []

    dlpack = DLPackArray.from_producer(
        cupy_producer(array, streams), device=array.__dlpack_device__()
    )
    assert streams == []

    result = cp.from_dlpack(dlpack)
    assert result.data.ptr == array.data.ptr
    assert cp.array_equal(result, array)
    assert len(streams) == 1


@pytest.mark.parametrize("non_blocking", [False, True])
def test_cupy_producer_side_stream(non_blocking):
    producer_stream = cp.cuda.Stream(non_blocking=True)
    with producer_stream:
        # enqueue enough work to still be running when the data is consumed
        array = cp.arange(4_000_000, dtype=cp.float64)
        for _ in range(20):
            array = cp.sqrt(array * array + 1.0)

    streams = []
    consumer_stream = cp.cuda.Stream(non_blocking=non_blocking)
    with consumer_stream:
        dlpack = DLPackArray.from_producer(
            cupy_producer(array, streams, producer_stream),
            device=array.__dlpack_device__(),
        )
        result = cp.from_dlpack(dlpack)
        total = float(result.sum())

    # the consumer stream was forwarded to cupy, which ordered the work producing the
    # data before the work on this stream
    assert streams == [consumer_stream.ptr]

    producer_stream.synchronize()
    assert total == pytest.approx(float(array.sum()))


def test_cupy_producer_torch_consumer():
    array = cp.random.rand(23, 6, 48)
    streams = []

    side_stream = torch.cuda.Stream()
    with torch.cuda.stream(side_stream):
        dlpack = DLPackArray.from_producer(
            cupy_producer(array, streams), device=array.__dlpack_device__()
        )
        result = torch.from_dlpack(dlpack)
        assert result.data_ptr() == array.data.ptr

    assert streams == [side_stream.cuda_stream]

    side_stream.synchronize()
    assert np.all(result.cpu().numpy() == array.get())
