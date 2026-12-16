import numpy as np
import pytest
import torch

from ctypes_dlpack import DLPackArray, array_as_dlpack


jax = pytest.importorskip("jax")
jnp = jax.numpy


def _jax_has_cuda():
    try:
        return len(jax.devices("cuda")) > 0
    except RuntimeError:
        return False


DEVICES = ["cpu"]
if _jax_has_cuda() and torch.cuda.is_available():
    DEVICES.append("cuda")


def create_jax_array(device):
    array = jnp.arange(300, dtype=jnp.float32).reshape(10, 30)
    return jax.device_put(array, jax.devices(device)[0])


def forwarding_producer(array, streams):
    """
    Producer for ``DLPackArray.from_producer``, forwarding everything to the
    ``__dlpack__`` of ``array`` and recording the streams it was called with.
    """

    def producer(*, stream, max_version, dl_device):
        streams.append(stream)
        return array_as_dlpack(
            array, stream=stream, max_version=max_version, dl_device=dl_device
        )

    return producer


@pytest.mark.parametrize("device", DEVICES)
def test_jax_to_ctypes(device):
    array = create_jax_array(device)
    # `DLPackArray(pointer)` requires the work producing the data to be finished
    array.block_until_ready()

    ptr = array_as_dlpack(array, max_version=(1, 0))
    tensor = torch.from_dlpack(DLPackArray(ptr))
    assert tensor.device.type == device
    assert np.all(tensor.cpu().numpy() == np.asarray(array))

    ptr = array_as_dlpack(array, max_version=(1, 0))
    result = jnp.from_dlpack(DLPackArray(ptr))
    assert result.devices() == array.devices()
    assert jnp.array_equal(result, array)


@pytest.mark.parametrize("device", DEVICES)
def test_ctypes_to_jax(device):
    tensor = torch.arange(300, dtype=torch.float32, device=device).reshape(10, 30)
    ptr = array_as_dlpack(tensor, max_version=(1, 0))
    if device == "cuda":
        # `DLPackArray(pointer)` requires the work producing the data to be finished
        torch.cuda.synchronize()

    result = jnp.from_dlpack(DLPackArray(ptr))
    assert result.devices() == {jax.devices(device)[0]}
    assert np.all(np.asarray(result) == tensor.cpu().numpy())


@pytest.mark.parametrize("device", DEVICES)
def test_jax_producer(device):
    # JAX records when the data of each array is ready, and orders it before the
    # consumer stream given to `__dlpack__`, without needing to synchronize
    array = create_jax_array(device)
    for _ in range(20):
        array = jnp.sqrt(array * array + 1.0)

    streams = []
    dlpack = DLPackArray.from_producer(
        forwarding_producer(array, streams), device=array.__dlpack_device__()
    )
    assert streams == []

    if device == "cuda":
        side_stream = torch.cuda.Stream()
        with torch.cuda.stream(side_stream):
            tensor = torch.from_dlpack(dlpack)
            total = float(tensor.sum())

        assert streams == [side_stream.cuda_stream]
    else:
        tensor = torch.from_dlpack(dlpack)
        total = float(tensor.sum())
        assert streams == [None]

    assert total == pytest.approx(float(array.sum()))


@pytest.mark.parametrize("device", DEVICES)
def test_jax_consumer_from_producer(device):
    tensor = torch.arange(300, dtype=torch.float32, device=device).reshape(10, 30)

    streams = []
    dlpack = DLPackArray.from_producer(
        forwarding_producer(tensor, streams), device=tensor.__dlpack_device__()
    )
    result = jnp.from_dlpack(dlpack)
    assert np.all(np.asarray(result) == tensor.cpu().numpy())

    assert len(streams) == 1
    if device == "cuda":
        # JAX gives its own stream, torch orders its current stream before it
        assert isinstance(streams[0], int)
    else:
        assert streams[0] is None
