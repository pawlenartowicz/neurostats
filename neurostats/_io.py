"""nilearn objects in, nilearn images out: ``masked`` and ``to_images``.

A masker, a mask image and an image are recognised by their attributes, so
nilearn is not imported to recognise anything. It is imported in one place:
to mask images through a mask image that came without a masker.
"""

from __future__ import annotations

import os

import numpy as np

from . import _arrays
from .domain import Domain


def _is_image(obj) -> bool:
    return hasattr(obj, "affine") and hasattr(obj, "dataobj")


def _is_masker(obj) -> bool:
    return hasattr(obj, "transform") and hasattr(obj, "inverse_transform")


def _is_images(data) -> bool:
    """One image or one file name, or a list or tuple that starts with one."""
    if isinstance(data, (list, tuple)) and data:
        data = data[0]
    return _is_image(data) or isinstance(data, (str, os.PathLike))


def _mask_image(host, name: str):
    """The mask image of ``host``: ``host.mask_img_`` for a fitted masker,
    ``host`` itself for an image, ``None`` for anything else. ``name`` is the
    argument name used in the errors."""
    if _is_masker(host):
        if not hasattr(host, "mask_img_"):
            raise ValueError(f"{name} is a masker that is not fitted; call its fit() first")
        if not _is_image(host.mask_img_):
            raise ValueError(
                f"{name} is a masker whose mask_img_ is not an image "
                f"(got {type(host.mask_img_).__name__}); surface maskers are not supported"
            )
        return host.mask_img_
    return host if _is_image(host) else None


# Images masked per call when masking in batches is safe: nilearn builds the
# whole 4-D image of a call before masking, so a batch bounds that peak.
_BATCH = 20

# Masker settings that act across images (signal cleaning over the image
# axis): with any of them on, a batch would change the result.
_ACROSS_IMAGES = (
    "standardize", "detrend", "low_pass", "high_pass", "high_variance_confounds", "clean_args", "runs",
)


def _transform(masker, data):
    """``masker.transform(data)``, in batches of ``_BATCH`` images when
    ``data`` is a longer list or tuple and the masker reports (``get_params``)
    none of ``_ACROSS_IMAGES`` set. The rows are then the same as one call's."""
    get_params = getattr(masker, "get_params", None)
    if not (isinstance(data, (list, tuple)) and len(data) > _BATCH and get_params is not None):
        return masker.transform(data)
    params = get_params(deep=False)
    if any(params.get(k) is not None and params.get(k) is not False for k in _ACROSS_IMAGES):
        return masker.transform(data)
    # Each batch goes straight into its rows: concatenating a list of batches would hold the data twice.
    first = masker.transform(data[:_BATCH])
    out = np.empty((len(data), first.shape[1]), dtype=first.dtype)
    out[:_BATCH] = first
    for i in range(_BATCH, len(data), _BATCH):
        out[i : i + _BATCH] = masker.transform(data[i : i + _BATCH])
    return out


def masked(data, space=None, conn: int | None = None):
    """``(y, domain, origin)`` of the ``data``, ``space`` and ``conn``
    arguments of ``Volume``.

    ``space`` and ``data``:

    - a ``Domain`` and an ``(n, V)`` array: used as they are; ``origin`` is
      ``None``;
    - a fitted masker and images: ``masker.transform(images)``, in batches
      when that gives the same rows (see :func:`_transform`);
    - a fitted masker and an ``(n, V)`` array: the array as it is;
    - a mask image and images: masked with a nilearn ``NiftiMasker`` built on
      that mask (the only case that imports nilearn);
    - a mask image and an ``(n, V)`` array: the array as it is.

    With a masker or a mask image the ``Domain`` is built from the mask
    (``masker.mask_img_``, or the mask image): a voxel is in the mask when its
    value is non-zero and finite, which is nilearn's rule. Node order is
    C-order over the mask, the column order of ``NiftiMasker.transform``
    (checked against nilearn 0.14.1 in
    ``tests/test_io.py::test_node_order_is_the_column_order_of_niftimasker_transform``).
    ``origin`` is the object given as ``space``.

    A masker is an object with ``transform`` and ``inverse_transform``; it is
    fitted when it also has ``mask_img_``. An image is an object with
    ``affine`` and ``dataobj``. Images as ``data`` are one image, one file
    name, or a list of them: whatever the masker's ``transform`` takes and
    turns into ``(n, V)``.

    ``conn``: 6, 18 or 26, the voxel connectivity of the ``Domain`` built
    from a masker or a mask image; ``None`` is 6. It must be left as ``None``
    with a ``Domain``.

    ``y`` is what :func:`_arrays.source` returns: a C-contiguous float32 or
    float64 array is kept as it is, with no copy; anything else is converted
    to float64.

    Raises ``ValueError`` for images with no ``space`` or with a ``Domain``,
    a masker that is not fitted, a masker whose ``mask_img_`` is not an image
    (a surface masker), a ``space`` of another kind, a mask that is not 3-D (a trailing axis of
    length 1 is dropped first),
    and data that are not ``(n, V)``.
    """
    images = _is_images(data)
    if isinstance(space, Domain):
        if conn is not None:
            raise ValueError("conn cannot be given with a Domain, which has its connectivity already")
        if images:
            raise ValueError("images need a fitted masker or a mask image as space, not a Domain")
        return _arrays.source(data, space.n_nodes), space, None
    if space is None and images:
        raise ValueError("images need a space: a fitted masker or a mask image")
    mask_img = _mask_image(space, "space")
    if mask_img is None:
        raise ValueError(
            f"space must be a Domain, a fitted masker or a mask image, got {type(space).__name__}"
        )
    domain = Domain.from_mask(_arrays.image_mask(mask_img), 6 if conn is None else conn)
    if images:
        if _is_masker(space):
            data = _transform(space, data)
        else:
            import copy

            from nilearn.maskers import NiftiMasker

            # nilearn zeroes the non-finite voxels of the mask it is given in place.
            data = _transform(NiftiMasker(mask_img=copy.deepcopy(space)).fit(), data)
    return _arrays.source(data, domain.n_nodes), domain, space


def target_mask(host, n_nodes: int):
    """``(mask image, Domain)`` of the ``target`` of a result with
    ``n_nodes`` nodes. Raises ``ValueError`` when ``host`` is ``None``, is
    not a fitted masker or a mask image, or has a mask without ``n_nodes``
    voxels."""
    if host is None:
        raise ValueError(
            "the result has no origin (it was computed from a Domain or loaded from a file); "
            "pass target, a fitted masker or a mask image"
        )
    mask_img = _mask_image(host, "target")
    if mask_img is None:
        raise ValueError(f"target must be a fitted masker or a mask image, got {type(host).__name__}")
    domain = Domain.from_mask(_arrays.image_mask(mask_img))
    if domain.n_nodes != n_nodes:
        raise ValueError(f"the result has {n_nodes} nodes, the mask of target has {domain.n_nodes} voxels")
    return mask_img, domain


def to_images(maps: dict, host) -> dict:
    """The node maps ``maps`` (``{key: (V,) array}``, all of one length) as
    images through ``host``, with the same keys.

    ``host``: a fitted masker or a mask image. Through a masker each map is
    ``masker.inverse_transform(map)`` (checked against nilearn 0.14.1 in
    ``tests/test_io.py::test_to_nilearn_equals_inverse_transform``). Through
    a mask image each map is an image of the mask's class, built on the
    mask's affine and a copy of its header with the data type set to
    float64. Every image is 0 outside the mask.

    Raises ``ValueError`` when ``host`` is ``None``, is not a fitted masker
    or a mask image, or has a mask without one voxel per node of the maps.
    """
    mask_img, domain = target_mask(host, len(next(iter(maps.values()))))
    if _is_masker(host):
        return {key: host.inverse_transform(vec) for key, vec in maps.items()}
    out = {}
    for key, vec in maps.items():
        volume = _arrays.scatter(vec, domain, 0.0)
        # The class copies the header, so the mask's own header stays as it is.
        img = type(mask_img)(volume, mask_img.affine, mask_img.header)
        # The header came with the mask's data type, often uint8; a file
        # written with it would round the map.
        img.set_data_dtype(volume.dtype)
        out[key] = img
    return out
