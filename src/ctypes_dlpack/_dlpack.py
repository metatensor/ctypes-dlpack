import ctypes
import sys
import threading
from typing import Any, Callable

from ._c_api import (
    DLPACK_FLAG_BITMASK_READ_ONLY,
    DLPACK_MAJOR_VERSION,
    DLPACK_MINOR_VERSION,
    DLDevice,
    DLDeviceType,
    DLManagedTensor,
    DLManagedTensorVersioned,
    DLPackVersion,
    DLTensor,
)


_PyCapsule_New = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
)(("PyCapsule_New", ctypes.pythonapi))

_PyCapsule_GetPointer = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))

_PyCapsule_SetName = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_SetName", ctypes.pythonapi)
)

_PyCapsule_GetName = ctypes.PYFUNCTYPE(ctypes.c_char_p, ctypes.py_object)(
    ("PyCapsule_GetName", ctypes.pythonapi)
)

_PyCapsule_GetName_c_void_p = ctypes.PYFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)(
    ("PyCapsule_GetName", ctypes.pythonapi)
)

_PyCapsule_GetPointer_c_void_p = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))

_PyMem_RawMalloc = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)(
    ("PyMem_RawMalloc", ctypes.pythonapi)
)

_PyMem_RawFree = ctypes.PYFUNCTYPE(None, ctypes.c_void_p)(
    ("PyMem_RawFree", ctypes.pythonapi)
)

_Py_IncRef = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_IncRef", ctypes.pythonapi))


def _immortal(callback):
    """Leak a reference to ``callback`` so it is never garbage-collected.

    The C function pointer of a ``CFUNCTYPE`` object is only valid while the Python
    object is alive. Deleters and capsule destructors can be called by other libraries
    at any time, including during interpreter shutdown after the module globals
    holding the callbacks have been cleared, so the callbacks must outlive the module.

    The callbacks themselves must also check ``sys.is_finalizing()`` (bound as a
    default argument, since module globals may already be cleared) and return early
    during shutdown, as they can not rely on module globals in this case.
    """
    _Py_IncRef(callback)
    return callback


DLPACK_VERSIONED_NAME = b"dltensor_versioned"
USED_DLPACK_VERSIONED_NAME = b"used_dltensor_versioned"
DLPACK_NAME = b"dltensor"
USED_DLPACK_NAME = b"used_dltensor"


def _versioned_capsule_destructor(capsule_ptr, _is_finalizing=sys.is_finalizing):
    """Release the ``DLManagedTensorVersioned`` held by a capsule.

    This is invoked by CPython when the capsule is garbage collected without having
    been consumed by a ``__dlpack__`` importer (i.e. its name is still
    ``dltensor_versioned``). Capsules renamed to ``used_dltensor_versioned`` have
    already been taken over by an importer and are left untouched.

    The argument is a raw ``void*`` (the capsule pointer) rather than
    ``py_object`` because CPython invokes the destructor during ``dealloc`` with
    the capsule already at refcount 0: wrapping it as ``py_object`` would INCREF
    then DECREF it back to 0, recursively re-triggering ``dealloc``.
    """
    if _is_finalizing():
        return

    if not capsule_ptr:
        return

    name = _PyCapsule_GetName_c_void_p(capsule_ptr)
    if name != DLPACK_VERSIONED_NAME:
        return

    ptr = _PyCapsule_GetPointer_c_void_p(capsule_ptr, DLPACK_VERSIONED_NAME)

    versioned_ptr = ctypes.cast(ptr, ctypes.POINTER(DLManagedTensorVersioned))
    versioned = versioned_ptr.contents
    if versioned.deleter:
        versioned.deleter(versioned_ptr)


# Keep the CFUNCTYPE alive forever, since CPython holds the destructor pointer
# inside the capsule.
_VERSIONED_CAPSULE_DESTRUCTOR_C = _immortal(
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(_versioned_capsule_destructor)
)


def _unversioned_capsule_destructor(capsule_ptr, _is_finalizing=sys.is_finalizing):
    """Release the ``DLManagedTensor`` held by a legacy capsule.

    See ``_versioned_capsule_destructor`` for why the argument is a raw
    ``void*`` instead of ``py_object``.
    """
    if _is_finalizing():
        return

    if not capsule_ptr:
        return

    name = _PyCapsule_GetName_c_void_p(capsule_ptr)
    if name != DLPACK_NAME:
        return

    ptr = _PyCapsule_GetPointer_c_void_p(capsule_ptr, DLPACK_NAME)

    unversioned_ptr = ctypes.cast(ptr, ctypes.POINTER(DLManagedTensor))
    unversioned = unversioned_ptr.contents
    if unversioned.deleter:
        unversioned.deleter(unversioned_ptr)


# Keep the CFUNCTYPE alive forever, since CPython holds the destructor pointer
# inside the capsule.
_UNVERSIONED_CAPSULE_DESTRUCTOR_C = _immortal(
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(_unversioned_capsule_destructor)
)


@_immortal
@ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensorVersioned))
def _versioned_wrapper_deleter(versioned_ptr, _is_finalizing=sys.is_finalizing):
    """Forward to the legacy deleter, then free the wrapper allocation."""
    if _is_finalizing():
        return

    if not versioned_ptr:
        return

    versioned = versioned_ptr.contents
    original_ptr = ctypes.cast(versioned.manager_ctx, ctypes.POINTER(DLManagedTensor))

    if original_ptr and original_ptr.contents.deleter:
        original_ptr.contents.deleter(original_ptr)

    _PyMem_RawFree(ctypes.cast(versioned_ptr, ctypes.c_void_p))


@_immortal
@ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))
def _unversioned_wrapper_deleter(unversioned_ptr, _is_finalizing=sys.is_finalizing):
    """Forward to the versioned deleter, then free the wrapper allocation."""
    if _is_finalizing():
        return

    if not unversioned_ptr:
        return

    unversioned = unversioned_ptr.contents
    original_ptr = ctypes.cast(
        unversioned.manager_ctx, ctypes.POINTER(DLManagedTensorVersioned)
    )

    if original_ptr and original_ptr.contents.deleter:
        original_ptr.contents.deleter(original_ptr)

    _PyMem_RawFree(ctypes.cast(unversioned_ptr, ctypes.c_void_p))


def _wrap_unversioned_as_versioned(unversioned_ptr):
    """Wrap a legacy DLManagedTensor pointer in a versioned allocation."""
    versioned_size = ctypes.sizeof(DLManagedTensorVersioned)
    versioned_mem = _PyMem_RawMalloc(versioned_size)
    if not versioned_mem:
        raise MemoryError("failed to allocate DLManagedTensorVersioned")

    try:
        versioned_ptr = ctypes.cast(
            versioned_mem, ctypes.POINTER(DLManagedTensorVersioned)
        )
        versioned = versioned_ptr.contents

        versioned.version = DLPackVersion()
        versioned.version.major = 1
        versioned.version.minor = 0
        versioned.manager_ctx = ctypes.cast(unversioned_ptr, ctypes.c_void_p)
        versioned.deleter = _versioned_wrapper_deleter
        versioned.flags = 0

        # DLManagedTensor starts with a DLTensor, so copying from the struct base
        # address into versioned.dl_tensor preserves the payload layout.
        ctypes.memmove(
            ctypes.addressof(versioned.dl_tensor),
            unversioned_ptr,
            ctypes.sizeof(DLTensor),
        )

        return versioned_ptr
    except BaseException:
        _PyMem_RawFree(versioned_mem)
        raise


def _wrap_versioned_as_unversioned(versioned_ptr):
    """Wrap a ``DLManagedTensorVersioned`` pointer in a legacy allocation.

    This is used to expose a versioned tensor to importers that only support the
    unversioned DLPack protocol (``max_version`` is ``None`` or has a major
    version of ``0``).
    """
    unversioned_size = ctypes.sizeof(DLManagedTensor)
    unversioned_mem = _PyMem_RawMalloc(unversioned_size)
    if not unversioned_mem:
        raise MemoryError("failed to allocate DLManagedTensor")

    try:
        unversioned_ptr = ctypes.cast(unversioned_mem, ctypes.POINTER(DLManagedTensor))
        unversioned = unversioned_ptr.contents

        unversioned.manager_ctx = ctypes.cast(versioned_ptr, ctypes.c_void_p)
        unversioned.deleter = _unversioned_wrapper_deleter

        # Both structs embed a ``DLTensor`` with identical layout; copy the
        # payload from the versioned struct into the legacy one.
        ctypes.memmove(
            ctypes.addressof(unversioned.dl_tensor),
            ctypes.addressof(versioned_ptr.contents.dl_tensor),
            ctypes.sizeof(DLTensor),
        )

        return unversioned_ptr
    except BaseException:
        _PyMem_RawFree(unversioned_mem)
        raise


# Function pointer type of ``DLManagedTensorVersioned.deleter``
_VERSIONED_DELETER_TYPE = dict(DLManagedTensorVersioned._fields_)["deleter"]

# State for ``_attach_keepalive``, indexed by the address of the
# ``DLManagedTensorVersioned``. Each entry contains the address of the original
# deleter of the tensor (or ``None`` if it was null) and the list of objects to keep
# alive. Entries are removed by ``_keepalive_deleter`` once the consumer releases
# the tensor.
_KEEPALIVE_REGISTRY: dict[int, tuple[int | None, list[Any]]] = {}


@_immortal
@ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensorVersioned))
def _keepalive_deleter(versioned_ptr, _is_finalizing=sys.is_finalizing):
    """Restore and call the original deleter, then release the keepalive objects."""
    if _is_finalizing():
        return

    if not versioned_ptr:
        return

    address = ctypes.cast(versioned_ptr, ctypes.c_void_p).value
    entry = _KEEPALIVE_REGISTRY.pop(address, None)
    if entry is None:
        return

    original_deleter_address, keepalive = entry
    if original_deleter_address is None:
        versioned_ptr.contents.deleter = _VERSIONED_DELETER_TYPE()
    else:
        original_deleter = _VERSIONED_DELETER_TYPE(original_deleter_address)
        versioned_ptr.contents.deleter = original_deleter
        original_deleter(versioned_ptr)

    # only release the keepalive objects once the original tensor is gone
    del entry, keepalive


def _attach_keepalive(versioned_ptr, keepalive):
    """Keep ``keepalive`` alive until the deleter of ``versioned_ptr`` is called.

    This modifies the ``DLManagedTensorVersioned`` in place, replacing its deleter
    with ``_keepalive_deleter``. The original deleter is restored before being
    called, so the producer sees its own struct unchanged.
    """
    address = ctypes.cast(versioned_ptr, ctypes.c_void_p).value
    entry = _KEEPALIVE_REGISTRY.get(address)
    if entry is not None:
        # the deleter was already replaced, add to the existing objects
        entry[1].append(keepalive)
        return

    versioned = versioned_ptr.contents
    # Store the address of the original deleter rather than ``versioned.deleter``
    # itself: ctypes returns a view into the struct memory for this field, which
    # would point to ``_keepalive_deleter`` once we overwrite it below.
    original_deleter_address = ctypes.cast(versioned.deleter, ctypes.c_void_p).value
    _KEEPALIVE_REGISTRY[address] = (original_deleter_address, [keepalive])
    versioned.deleter = _keepalive_deleter


def _make_dlpack_versioned_capsule(dl_managed_versioned_ptr):
    ptr_value = ctypes.cast(dl_managed_versioned_ptr, ctypes.c_void_p).value
    if not ptr_value:
        raise ValueError("DLManagedTensorVersioned pointer is null")

    destructor = ctypes.cast(_VERSIONED_CAPSULE_DESTRUCTOR_C, ctypes.c_void_p)
    return _PyCapsule_New(ptr_value, DLPACK_VERSIONED_NAME, destructor)


def _make_dlpack_capsule(dl_managed_ptr):
    ptr_value = ctypes.cast(dl_managed_ptr, ctypes.c_void_p).value
    if not ptr_value:
        raise ValueError("DLManagedTensor pointer is null")

    destructor = ctypes.cast(_UNVERSIONED_CAPSULE_DESTRUCTOR_C, ctypes.c_void_p)
    return _PyCapsule_New(ptr_value, DLPACK_NAME, destructor)


def _call_dlpack_with_fallbacks(array, stream, max_version, dl_device, copy):
    """Call ``array.__dlpack__``, falling back to the legacy signature if needed.

    This first tries the ``2023.12`` array API signature (with ``max_version``,
    ``dl_device``, and ``copy``). Producers implementing the older ``2021.12``
    signature (with only ``stream``, e.g. torch < 2.9 and numpy < 2.1) raise a
    ``TypeError`` for the unknown arguments, and are then called again without them.

    The fallback is only used when dropping the arguments does not change the
    result: legacy producers never copy, so ``copy=True`` raises instead; and the
    caller checks the device of the result. ``stream`` is always forwarded, so the
    producer can synchronize with it.
    """
    try:
        return array.__dlpack__(
            stream=stream,
            max_version=max_version,
            dl_device=dl_device,
            copy=copy,
        )
    except TypeError as error:
        if copy:
            raise BufferError(
                "`copy=True` is not supported by this array's `__dlpack__`, "
                "which does not accept the `copy` argument"
            ) from error

    if stream is None:
        # same as `stream=None`, and also works for producers without `stream`
        return array.__dlpack__()
    else:
        return array.__dlpack__(stream=stream)


# Streams that are never valid in `__dlpack__`, per device type. Devices without
# entries in this dict do not have streams, and only accept `stream=None`.
_INVALID_STREAMS = {
    DLDeviceType.kDLCUDA: (0,),
    DLDeviceType.kDLROCM: (1, 2),
}


def _check_versioned_pointer(pointer, name):
    if not isinstance(pointer, ctypes.POINTER(DLManagedTensorVersioned)):
        raise TypeError(
            f"{name} must be a ctypes.POINTER(DLManagedTensorVersioned), "
            f"got {type(pointer).__name__}"
        )

    if not pointer:
        raise ValueError(f"{name} is null")


def _pointer_to_capsule(pointer, max_version):
    """Create a ``PyCapsule`` for ``pointer``, following the DLPack version requested
    by the consumer in ``max_version``.

    If this function fails, ``pointer`` is still owned by the caller.
    """
    if max_version is not None and max_version[0] != 0:
        return _make_dlpack_versioned_capsule(pointer)

    # The caller only supports the unversioned DLPack protocol (or did not request a
    # specific version): wrap our versioned tensor into a legacy ``DLManagedTensor``
    # capsule.
    if pointer[0].flags & DLPACK_FLAG_BITMASK_READ_ONLY:
        # follow numpy and torch behavior and reject read-only data when the consumer
        # does not support the versioned protocol
        raise BufferError(
            "can not export read-only data with the unversioned DLPack protocol, "
            "pass max_version=(1, 0) or higher"
        )

    unversioned_ptr = _wrap_versioned_as_unversioned(pointer)
    try:
        return _make_dlpack_capsule(unversioned_ptr)
    except BaseException:
        # only free the wrapper: calling its deleter would also release ``pointer``,
        # which is still owned by the caller
        _PyMem_RawFree(ctypes.cast(unversioned_ptr, ctypes.c_void_p))
        raise


class DLPackArray:
    """
    Python object implementing the ``__dlpack__`` protocol for data only available
    through a ctypes pointer to a ``DLManagedTensorVersioned``. This allows the data to
    be passed to other libraries that support DLPack, while ensuring that it is only
    exported once and that the underlying memory is freed when the object is garbage
    collected.

    There are two ways to create a ``DLPackArray``: from an existing pointer (with the
    constructor), or from a function producing the pointer when the data is exported
    (with :py:meth:`DLPackArray.from_producer`). They differ in how they handle the
    ``stream`` given by consumers working on a GPU. For example, ``torch.from_dlpack``
    passes the current torch stream, which is ``stream=1`` for CUDA tensors on the
    legacy default stream. The array API standard requires the producer to make sure the
    data is ready to be used on this stream.

    An existing pointer can not be synchronized with anything, so the code creating it
    must make sure that the data can be used on any stream: all the work producing the
    data must be finished on the device (for example after
    :py:func:`torch.cuda.synchronize`). Work that is only ordered before later work on
    one stream is not enough, since the consumer might use another stream. In
    particular, :py:func:`array_as_dlpack` with ``stream=None`` only orders the data
    before the work on the legacy default stream for CUDA tensors from torch.

    A function producing the pointer receives the ``stream`` given by the consumer, and
    can forward it to the original data producer (for example with
    :py:func:`array_as_dlpack`). This orders the data on the consumer stream without
    having to synchronize the whole device.

    >>> import numpy as np
    >>> import torch
    >>> # Get the pointer in some way
    >>> pointer = ...
    >>> array = DLPackArray(pointer)
    >>> # the array can be used with `from_dlpack`
    >>> use_numpy = True
    >>> if use_numpy:
    ...     np_array = np.from_dlpack(array)
    ...     print(np_array.shape)
    ... else:
    ...     torch_tensor = torch.from_dlpack(array)
    ...     print(torch_tensor.shape)
    """

    def __init__(
        self,
        pointer: ctypes.POINTER(DLManagedTensorVersioned),
        *,
        keepalive: Any = None,
    ):
        """
        :param pointer: pointer to a ``DLManagedTensorVersioned`` to be re-exposed as
            Python object following the ``__dlpack__`` protocol. The ``DLPackArray``
            takes ownership of the pointer. All the work producing the data must be
            finished, see the class documentation.
        :param keepalive: arbitrary Python object to keep alive as long as the data in
            ``pointer`` is alive, i.e. until the ``DLManagedTensorVersioned`` deleter is
            called. Objects stored in ``keepalive`` are kept alive by a global registry
            which is not visible to the garbage collector, meaning that reference cycles
            going through ``keepalive`` will never be collected.
        """
        _check_versioned_pointer(pointer, "`pointer`")

        if keepalive is not None:
            _attach_keepalive(pointer, keepalive)

        device = pointer[0].dl_tensor.device

        self._lock = threading.RLock()
        self._pointer = pointer
        self._producer = None
        self._keepalive = None
        self._device = (device.device_type.value, device.device_id)

    @classmethod
    def from_producer(
        cls,
        producer: Callable[..., ctypes.POINTER(DLManagedTensorVersioned)],
        *,
        device: DLDevice | tuple[int, int],
        keepalive: Any = None,
    ) -> "DLPackArray":
        """
        Create a ``DLPackArray`` calling ``producer`` to get the data when it is
        exported with ``__dlpack__``, instead of wrapping an existing pointer.

        ``producer`` is called with the keyword arguments ``stream``, ``max_version``
        and ``dl_device``, and must return a new pointer to a
        ``DLManagedTensorVersioned``, which is then owned by the ``DLPackArray``:

        - ``stream`` is the stream given by the consumer, as-is. ``producer`` must make
          sure the data is ready to be used on this stream, following the array API
          standard for ``__dlpack__``;
        - ``max_version`` is the DLPack version supported by the consumer, as a
          ``(major, minor)`` tuple, capped to the version supported by this library.
          This is always at least ``(1, 0)``, since ``DLPackArray`` converts the data to
          the unversioned protocol itself for consumers that need it;
        - ``dl_device`` is the device requested by the consumer as a ``(device_type,
          device_id)`` tuple, or ``None`` for the device given to this function.

        ``producer`` should raise ``BufferError`` if it can not fulfill the request. It
        is not called if the array is never exported, and can be called again if a
        previous export failed (in which case the pointer it returned in the first call,
        if any, is released).

        ``producer`` is called when the consumer imports the data, which can be long
        after the data was produced, and from a different context. Libraries such as
        torch and CuPy do not record which stream produced an array: when ``stream`` is
        forwarded to their ``__dlpack__``, they order the work submitted to their
        *current* stream before the work on ``stream``. If the data was produced on a
        stream that might not be the current one when ``producer`` is called, then
        ``producer`` should make this stream current before calling ``__dlpack__``
        (for example with :py:func:`torch.cuda.stream`), by recording it when creating
        the ``DLPackArray`` if needed. Otherwise, nothing orders the work producing the
        data before the consumer's work.

        :param producer: function producing the data, see above
        :param device: the device on which ``producer`` creates the data when
            ``dl_device`` is ``None``, returned by ``__dlpack_device__``
        :param keepalive: arbitrary Python object to keep alive as long as the data
            returned by ``producer`` is alive. Objects stored in ``keepalive`` are kept
            alive by a global registry which is not visible to the garbage collector,
            meaning that reference cycles going through ``keepalive`` will never be
            collected.

        >>> import numpy as np
        >>> from ctypes_dlpack import array_as_dlpack
        >>> data = np.arange(12)
        >>> def producer(*, stream, max_version, dl_device):
        ...     return array_as_dlpack(
        ...         data, stream=stream, max_version=max_version, dl_device=dl_device
        ...     )
        >>> array = DLPackArray.from_producer(producer, device=(1, 0))
        >>> np.from_dlpack(array).shape
        (12,)
        """
        if not callable(producer):
            raise TypeError(
                f"`producer` must be callable, got {type(producer).__name__}"
            )

        if isinstance(device, DLDevice):
            device = (int(device.device_type.value), device.device_id)
        elif not (
            isinstance(device, tuple)
            and len(device) == 2
            and isinstance(device[0], int)
            and isinstance(device[1], int)
        ):
            raise TypeError(
                "`device` must be a DLDevice or a 2-tuple of ints, "
                f"got {type(device).__name__}"
            )

        self = cls.__new__(cls)
        self._lock = threading.RLock()
        self._pointer = None
        self._producer = producer
        self._keepalive = keepalive
        self._device = device
        return self

    def __del__(self):
        pointer = getattr(self, "_pointer", None)
        if pointer is None:
            return

        self._pointer = None
        if pointer.contents.deleter:
            pointer.contents.deleter(pointer)

    def __dlpack__(
        self,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ):
        with self._lock:
            if self._pointer is None and self._producer is None:
                raise RuntimeError("can not call __dlpack__ twice on DLPackArray")

            assert self._producer is not None or self._pointer is not None

            if copy:
                raise BufferError("only `copy=False` is supported")

            if self._producer is None:
                return self._export_pointer(stream, max_version, dl_device)

            producer = self._producer
            # prevent producer from using this DLPackArray recursively
            self._producer = None
            try:
                result = self._export_from_producer(
                    producer, stream, max_version, dl_device
                )
            except BaseException:
                self._producer = producer
                raise

            # the keepalive is now attached to the exported data
            self._keepalive = None
            return result

    def _export_pointer(self, stream, max_version, dl_device):
        device_type = self._device[0]

        # The data is already ready to be used on any stream (see the class
        # documentation), so any valid stream is accepted
        if stream is not None:
            if device_type not in _INVALID_STREAMS:
                raise BufferError(
                    f"invalid stream={stream!r} for device type {device_type}, "
                    "only stream=None is supported for devices without streams"
                )

            if not isinstance(stream, int) or stream in _INVALID_STREAMS[device_type]:
                raise BufferError(
                    f"invalid stream={stream!r} for device type {device_type}"
                )

        if dl_device is not None and tuple(dl_device) != self._device:
            raise BufferError("device conversion is not supported")

        result = _pointer_to_capsule(self._pointer, max_version)
        self._pointer = None
        return result

    def _export_from_producer(self, producer, stream, max_version, dl_device):
        if max_version is None or max_version[0] == 0:
            # `_pointer_to_capsule` will convert the data to the unversioned
            # protocol, request the oldest version with the same layout
            requested_version = (1, 0)
        else:
            requested_version = min(
                tuple(max_version), (DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION)
            )

        if dl_device is not None:
            dl_device = tuple(dl_device)

        pointer = producer(
            stream=stream,
            max_version=requested_version,
            dl_device=dl_device,
        )
        _check_versioned_pointer(pointer, "the pointer returned by `producer`")

        try:
            expected_device = self._device if dl_device is None else dl_device
            actual_device = pointer[0].dl_tensor.device
            actual_device = (actual_device.device_type.value, actual_device.device_id)
            if actual_device != expected_device:
                raise BufferError(
                    "DLPack device mismatch in the data returned by `producer`: "
                    f"expected type={expected_device[0]} id={expected_device[1]}, "
                    f"got type={actual_device[0]} id={actual_device[1]}"
                )

            if self._keepalive is not None:
                _attach_keepalive(pointer, self._keepalive)

            return _pointer_to_capsule(pointer, max_version)
        except BaseException:
            if pointer.contents.deleter:
                pointer.contents.deleter(pointer)
            raise

    def __dlpack_device__(self):
        with self._lock:
            if self._pointer is None and self._producer is None:
                raise RuntimeError("can not query __dlpack_device__ after __dlpack__")

            return self._device

    def __repr__(self):
        if self._pointer is None and self._producer is None:
            return "<DLPackArray (consumed)>"

        return "<DLPackArray>"


def array_as_dlpack(
    array,
    *,
    stream=None,
    max_version: DLPackVersion | tuple[int, int] | None = None,
    dl_device: DLDevice | tuple[int, int] | None = None,
    copy: bool | None = None,
    keepalive: Any = None,
) -> ctypes.POINTER(DLManagedTensorVersioned):
    """
    Get a ctypes pointer to a ``DLManagedTensorVersioned`` struct from any array
    implementing the ``__dlpack__`` protocol. See
    https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html
    for the protocol specification.

    This function will try to work with older version of the ``__dlpack__`` protocol,
    wrapping the unversioned ``DLManagedTensor`` returned into a
    ``DLManagedTensorVersioned``. In this case, ``max_version``, ``dl_device`` and
    ``copy`` are not passed to ``__dlpack__``, and ``copy=True`` raises a
    ``BufferError`` since legacy producers never copy the data.

    :param array: any array type that implements the ``__dlpack__`` protocol
    :param stream: the CUDA or ROCm synchronization stream, passed as-is to the
        ``__dlpack__`` method of ``array``.
    :param max_version: the maximum DLPack version that the caller of this function
        supports. If this is a ``DLPackVersion``, it is converted to the 2-tuple
        expected by ``__dlpack__``.
    :param dl_device: the DLPack device type. Default is ``None``, meaning the exported
        pointer should be on the same device as ``array``. If this is a ``DLDevice``, it
        is converted to the 2-tuple expected by ``__dlpack__``. A ``BufferError`` is
        raised if the data returned by ``array`` is on another device, which can happen
        for producers that do not support ``dl_device``.
    :param copy: boolean indicating whether or not to copy the input.
    :param keepalive: arbitrary Python object to keep alive as long as the returned
        ``DLManagedTensorVersioned`` is alive, i.e. until its deleter is called. Objects
        stored in ``keepalive`` are kept alive by a global registry which is not visible
        to the garbage collector, meaning that reference cycles going through
        ``keepalive`` will never be collected.
    """

    if max_version is None:
        max_version_tuple = None
    elif isinstance(max_version, DLPackVersion):
        max_version_tuple = (max_version.major, max_version.minor)
    elif (
        isinstance(max_version, tuple)
        and len(max_version) == 2
        and isinstance(max_version[0], int)
        and isinstance(max_version[1], int)
    ):
        max_version_tuple = max_version
    else:
        raise TypeError(
            "`max_version` must be a DLPackVersion, a 2-tuple of ints, or None; "
            f"got {type(max_version).__name__}"
        )

    if dl_device is None:
        dl_device_tuple = None
    elif isinstance(dl_device, DLDevice):
        dl_device_tuple = (int(dl_device.device_type.value), dl_device.device_id)
    elif (
        isinstance(dl_device, tuple)
        and len(dl_device) == 2
        and isinstance(dl_device[0], int)
        and isinstance(dl_device[1], int)
    ):
        dl_device_tuple = dl_device
    else:
        raise TypeError(
            "`dl_device` must be a DLDevice, a 2-tuple of ints, or None; "
            f"got {type(dl_device).__name__}"
        )

    capsule = _call_dlpack_with_fallbacks(
        array,
        stream,
        max_version_tuple,
        dl_device_tuple,
        copy,
    )
    capsule_name = _PyCapsule_GetName(capsule)

    if capsule_name == DLPACK_VERSIONED_NAME:
        pointer = _PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_NAME)
        result = ctypes.cast(pointer, ctypes.POINTER(DLManagedTensorVersioned))
        _PyCapsule_SetName(capsule, USED_DLPACK_VERSIONED_NAME)

    elif capsule_name == DLPACK_NAME:
        pointer = _PyCapsule_GetPointer(capsule, DLPACK_NAME)
        unversioned_ptr = ctypes.cast(pointer, ctypes.POINTER(DLManagedTensor))
        result = _wrap_unversioned_as_versioned(unversioned_ptr)

        # Only disown the capsule once ``result`` is fully built; if SetName ran
        # earlier and any subsequent step raised, the capsule destructor would
        # see the ``used_`` name and skip the deleter, leaking the source tensor.
        _PyCapsule_SetName(capsule, USED_DLPACK_NAME)
    else:
        # unexpected capsule name, ``capsule_name`` is ``None`` for unnamed capsules
        name = capsule_name.decode() if capsule_name else "NULL"
        raise RuntimeError(
            f"unexpected capsule name: {name}; expected 'dltensor' "
            "or 'dltensor_versioned'"
        )

    actual_device = result.contents.dl_tensor.device
    actual_device = (actual_device.device_type.value, actual_device.device_id)
    if dl_device_tuple is not None and actual_device != dl_device_tuple:
        if result.contents.deleter:
            result.contents.deleter(result)

        raise BufferError(
            "DLPack device mismatch: "
            f"expected type={dl_device_tuple[0]} id={dl_device_tuple[1]}, "
            f"got type={actual_device[0]} id={actual_device[1]}"
        )

    if keepalive is not None:
        try:
            _attach_keepalive(result, keepalive)
        except BaseException:
            if result.contents.deleter:
                result.contents.deleter(result)
            raise

    return result
