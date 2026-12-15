import ctypes
import gc
import threading

import numpy as np
import pytest
import torch

from ctypes_dlpack import (
    DLPACK_FLAG_BITMASK_READ_ONLY,
    DLDevice,
    DLDeviceType,
    DLPackArray,
    DLPackVersion,
    array_as_dlpack,
)
from ctypes_dlpack._c_api import DLManagedTensorVersioned


_Deleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensorVersioned))


def create_numpy_array():
    return np.random.rand(2, 3, 4)


def create_torch_array():
    return torch.rand(23, 6, 48, dtype=torch.float16)


@pytest.mark.parametrize("array", [create_numpy_array(), create_torch_array()])
def test_unconsumed_capsule_runs_deleter(array):
    """A capsule produced by ``DLPackArray.__dlpack__`` but never consumed by an
    importer must still release the underlying ``DLManagedTensorVersioned`` via
    the capsule destructor when garbage collected."""

    calls = []
    keepalive = []

    def tracking_deleter(original):
        # Extract the raw function-pointer address: ``_Deleter(original)``
        # would treat ``original`` as a Python callable and wrap it in a
        # trampoline that calls back into ``original`` (recursing forever).
        original_addr = ctypes.cast(original, ctypes.c_void_p).value
        original_cb = _Deleter(original_addr)

        def deleter(ptr):
            calls.append(1)
            if original_cb:
                original_cb(ptr)

        # Keep the trampoline alive: only the raw function pointer is stored in
        # the struct, so the Python-side ``_Deleter`` must be retained.
        cb = _Deleter(deleter)
        keepalive.append(cb)
        return cb

    ptr = array_as_dlpack(
        array,
        dl_device=DLDevice(DLDeviceType.kDLCPU, 0),
        stream=None,
        max_version=DLPackVersion(1, 0),
    )
    # Replace the original deleter with a tracking one to observe the call.
    ptr[0].deleter = tracking_deleter(ptr[0].deleter)

    dlpack = DLPackArray(ptr)
    capsule = dlpack.__dlpack__()
    assert len(calls) == 0

    del capsule
    gc.collect()
    assert len(calls) == 1


def dlpack_array_on(device_type):
    """CPU data labelled as living on ``device_type``, to check the stream handling
    without a GPU. The data must not be read."""
    ptr = array_as_dlpack(create_numpy_array(), stream=None, max_version=(1, 0))
    ptr.contents.dl_tensor.device.device_type = device_type
    return DLPackArray(ptr)


@pytest.mark.parametrize(
    "device_type, stream",
    [
        (DLDeviceType.kDLCPU, None),
        (DLDeviceType.kDLCUDA, None),
        (DLDeviceType.kDLCUDA, 1),
        (DLDeviceType.kDLCUDA, 2),
        (DLDeviceType.kDLCUDA, -1),
        (DLDeviceType.kDLCUDA, 0x7F3A),
        (DLDeviceType.kDLROCM, None),
        (DLDeviceType.kDLROCM, 0),
        (DLDeviceType.kDLROCM, -1),
        (DLDeviceType.kDLROCM, 0x7F3A),
    ],
)
def test_valid_streams_are_accepted(device_type, stream):
    capsule = dlpack_array_on(device_type).__dlpack__(stream=stream)
    assert type(capsule).__name__ == "PyCapsule"


@pytest.mark.parametrize(
    "device_type, stream",
    [
        (DLDeviceType.kDLCPU, 0),
        (DLDeviceType.kDLCPU, 1),
        (DLDeviceType.kDLCPU, -1),
        (DLDeviceType.kDLCUDA, 0),
        (DLDeviceType.kDLCUDA, "default"),
        (DLDeviceType.kDLROCM, 1),
        (DLDeviceType.kDLROCM, 2),
        (DLDeviceType.kDLROCM, "default"),
    ],
)
def test_invalid_streams_are_rejected(device_type, stream):
    array = dlpack_array_on(device_type)
    with pytest.raises(BufferError, match="invalid stream="):
        array.__dlpack__(stream=stream)

    # the failed export did not consume the data
    capsule = array.__dlpack__(stream=None)
    assert type(capsule).__name__ == "PyCapsule"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_torch_cuda_consumer():
    """``torch.from_dlpack`` passes ``stream=1`` for data on CUDA."""
    array = torch.rand(5, 3, device="cuda")
    ptr = array_as_dlpack(array, stream=None, max_version=(1, 0))

    result = torch.from_dlpack(DLPackArray(ptr))
    assert result.device == array.device
    assert torch.equal(result, array)

    # any stream is accepted once the work producing the data is finished
    ptr = array_as_dlpack(array, stream=None, max_version=(1, 0))
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = torch.from_dlpack(DLPackArray(ptr))
    assert torch.equal(result, array)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_torch_cuda_producer_side_stream():
    """The stream of the consumer is forwarded to the original producer."""
    array = torch.rand(5, 3, device="cuda")
    streams = []

    def producer(*, stream, max_version, dl_device):
        streams.append(stream)
        return array_as_dlpack(
            array, stream=stream, max_version=max_version, dl_device=dl_device
        )

    side_stream = torch.cuda.Stream()
    with torch.cuda.stream(side_stream):
        dlpack = DLPackArray.from_producer(producer, device=array.__dlpack_device__())
        result = torch.from_dlpack(dlpack)
        assert torch.equal(result, array)

    assert streams == [side_stream.cuda_stream]


class RecordingProducer:
    """Producer for ``DLPackArray.from_producer``, recording the arguments of all
    calls. The data is labelled as living on ``device_type`` if given, and must not be
    read in this case."""

    def __init__(self, array, device_type=None):
        self.array = array
        self.device_type = device_type
        self.calls = []

    def __call__(self, *, stream, max_version, dl_device):
        self.calls.append((stream, max_version, dl_device))
        ptr = array_as_dlpack(self.array, max_version=max_version)
        if self.device_type is not None:
            ptr.contents.dl_tensor.device.device_type = self.device_type
        return ptr


def test_producer():
    array = create_numpy_array()
    producer = RecordingProducer(array)
    dlpack = DLPackArray.from_producer(
        producer, device=DLDevice(DLDeviceType.kDLCPU, 0)
    )
    assert repr(dlpack) == "<DLPackArray>"

    # the producer is only called when exporting the data
    assert dlpack.__dlpack_device__() == (DLDeviceType.kDLCPU, 0)
    assert producer.calls == []

    assert np.all(np.from_dlpack(dlpack) == array)
    assert len(producer.calls) == 1
    assert producer.calls[0][0] is None
    assert producer.calls[0][2] is None

    assert repr(dlpack) == "<DLPackArray (consumed)>"
    with pytest.raises(RuntimeError, match="can not call __dlpack__ twice"):
        dlpack.__dlpack__()

    with pytest.raises(RuntimeError, match="can not query __dlpack_device__"):
        dlpack.__dlpack_device__()


def test_producer_device_mismatch():
    array = create_numpy_array()
    producer = RecordingProducer(array)

    # the producer returns data on another device than the one given at construction
    dlpack = DLPackArray.from_producer(producer, device=(DLDeviceType.kDLCUDA, 0))
    with pytest.raises(BufferError, match="DLPack device mismatch"):
        dlpack.__dlpack__()

    # the producer ignores the device requested by the consumer
    dlpack = DLPackArray.from_producer(producer, device=(DLDeviceType.kDLCPU, 0))
    with pytest.raises(BufferError, match="DLPack device mismatch"):
        dlpack.__dlpack__(dl_device=(DLDeviceType.kDLCUDA, 0))

    # the failed export did not consume the data
    assert np.all(np.from_dlpack(dlpack) == array)
    assert len(producer.calls) == 3


def test_producer_failure():
    array = create_numpy_array()
    calls = []

    def producer(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BufferError("can not produce the data")
        return array_as_dlpack(array, max_version=kwargs["max_version"])

    dlpack = DLPackArray.from_producer(producer, device=(1, 0))
    with pytest.raises(BufferError, match="can not produce the data"):
        dlpack.__dlpack__()

    # the producer is called again for the next export
    assert np.all(np.from_dlpack(dlpack) == array)
    assert len(calls) == 2

    # `copy=True` is rejected before calling the producer
    dlpack = DLPackArray.from_producer(producer, device=(1, 0))
    with pytest.raises(BufferError, match="only `copy=False` is supported"):
        dlpack.__dlpack__(copy=True)
    assert len(calls) == 2


class _KeepAlive:
    def __init__(self, deleted: list):
        self._deleted = deleted

    def __del__(self):
        self._deleted.append(True)


def test_producer_keepalive():
    array = create_numpy_array()

    # keepalive released when the array is garbage collected without being used
    deleted = []
    producer = RecordingProducer(array)
    dlpack = DLPackArray.from_producer(
        producer, device=(1, 0), keepalive=_KeepAlive(deleted)
    )
    del dlpack
    assert deleted == [True]
    assert producer.calls == []

    # keepalive released only once the consumer releases the data
    for max_version in [(1, 0), None]:
        deleted = []
        dlpack = DLPackArray.from_producer(
            producer, device=(1, 0), keepalive=_KeepAlive(deleted)
        )
        if max_version is None:
            tensor = torch.utils.dlpack.from_dlpack(dlpack.__dlpack__())
        else:
            tensor = torch.from_dlpack(dlpack)
        del dlpack
        assert deleted == []

        assert torch.all(tensor == torch.from_numpy(array))
        del tensor
        assert deleted == [True]


def _export(array, max_version, barrier, capsules, errors):
    barrier.wait()
    try:
        capsules.append(array.__dlpack__(max_version=max_version))
    except RuntimeError as error:
        errors.append(error)


@pytest.mark.parametrize("from_producer", [False, True])
@pytest.mark.parametrize("max_version", [None, (1, 0)])
def test_concurrent_dlpack_exports_once(max_version, from_producer):
    """Only one of the threads calling ``__dlpack__`` concurrently gets the data,
    the others get an error."""
    n_threads = 8
    for _ in range(50):
        if from_producer:
            producer = RecordingProducer(create_numpy_array())
            array = DLPackArray.from_producer(producer, device=(1, 0))
        else:
            array = DLPackArray(
                array_as_dlpack(create_numpy_array(), max_version=(1, 0))
            )
        barrier = threading.Barrier(n_threads)
        capsules = []
        errors = []

        threads = [
            threading.Thread(
                target=_export, args=(array, max_version, barrier, capsules, errors)
            )
            for _ in range(n_threads)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(capsules) == 1
        assert len(errors) == n_threads - 1
        if from_producer:
            assert len(producer.calls) == 1


def test_read_only_requires_versioned_protocol():
    array = np.arange(12)
    array.flags.writeable = False

    ptr = array_as_dlpack(array, max_version=(1, 0))
    assert ptr.contents.flags & DLPACK_FLAG_BITMASK_READ_ONLY
    dlpack = DLPackArray(ptr)

    # the legacy protocol can not carry the read-only flag
    message = (
        "can not export read-only data with the unversioned DLPack protocol, "
        "pass max_version=\\(1, 0\\) or higher"
    )
    for max_version in [None, (0, 8)]:
        with pytest.raises(BufferError, match=message):
            dlpack.__dlpack__(max_version=max_version)

    # the failed export did not consume the data
    result = np.from_dlpack(dlpack)
    assert not result.flags.writeable
    assert np.all(result == array)
