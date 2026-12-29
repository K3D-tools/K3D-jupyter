import warnings
import weakref
from functools import reduce
from typing import Any, Optional, Tuple
from typing import List as TypingList

import numpy as np

_epsilon = 1e-6
_PLACEMENT = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "translation", "rotation", "scaling", "model_matrix")
_MATRICES = ("parent_matrix", "custom_matrix", "model_matrix")


def _as_matrix(value: Any) -> Any:
    """A 4x4 float32 matrix, or a dict of them for a time series."""
    if isinstance(value, dict) and value:
        return {time: _as_matrix(frame) for time, frame in value.items()}
    if isinstance(value, dict):
        return np.identity(4, dtype=np.float32)
    return np.array(value, dtype=np.float32).reshape((4, 4))


def _parts(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translation and rotation of a matrix, and the scale and shear left over."""
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if np.linalg.det(linear) < 0.0:
        scale[0] = -scale[0]

    # the nearest rotation: a flattened axis, which has no direction, gets one here
    left, _, right = np.linalg.svd(linear / np.where(scale == 0.0, 1.0, scale))
    rotation = left @ np.diag([1.0, 1.0, np.linalg.det(left @ right)]) @ right

    return np.asarray(matrix, dtype=np.float64)[:3, 3], rotation, rotation.T @ linear


def _turn(rotation: np.ndarray, part: float) -> np.ndarray:
    """A part of a rotation, about its own axis."""
    angle = np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-7:
        return np.identity(3)

    # of the symmetric part, whose axis is there for a half turn too
    values, vectors = np.linalg.eigh((rotation + rotation.T) / 2.0)
    axis = vectors[:, np.argmax(values)]
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if axis @ skew < 0.0:
        axis = -axis

    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.identity(3) + np.sin(part * angle) * cross + (1.0 - np.cos(part * angle)) * (cross @ cross)


def _between(a: np.ndarray, b: np.ndarray, part: float) -> np.ndarray:
    """Between two matrices as the browser goes: a rotation turns, it does not shrink on the way."""
    (move_a, turn_a, rest_a), (move_b, turn_b, rest_b) = _parts(a), _parts(b)
    # out of nothing, or into it: there is no turn of its own to start from
    if not rest_a.any():
        turn_a = turn_b
    elif not rest_b.any():
        turn_b = turn_a
    matrix = np.identity(4)
    matrix[:3, :3] = turn_a @ _turn(turn_a.T @ turn_b, part) @ (rest_a * (1.0 - part) + rest_b * part)
    matrix[:3, 3] = move_a * (1.0 - part) + move_b * part
    return matrix


def _matrix_at(matrix: Any, time: Any) -> np.ndarray:
    """The matrix at a time, between keyframes as the browser has it."""
    if not isinstance(matrix, dict):
        return matrix
    if time in matrix:
        return matrix[time]

    keys = sorted(matrix, key=float)
    times = [float(key) for key in keys]
    after = min(max(int(np.searchsorted(times, float(time))), 1), len(keys) - 1)
    if after == 0:
        return matrix[keys[0]]

    low, high = times[after - 1], times[after]
    part = min(max((float(time) - low) / (high - low), 0.0), 1.0)
    return _between(matrix[keys[after - 1]], matrix[keys[after]], part)


def get_bounds_fit_matrix(
        xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float
) -> np.ndarray:
    """Return a 4x4 transform matrix mapping the default bounding box [-0.5, 0.5, ...] into a custom bounding box.

    Parameters
    ----------
    xmin, xmax, ymin, ymax, zmin, zmax : float
        Bounds for the target box.

    Returns
    -------
    ndarray
        4x4 transformation matrix.
    """
    # Validate all arguments are floats
    for name, value in locals().copy().items():
        try:
            float(value)
        except (TypeError, ValueError):
            raise TypeError(
                "%s: expected float, %s given" % (name, type(value).__name__)
            ) from None
    # Create diagonal scaling matrix and set translation
    matrix = np.diagflat(
        np.array((xmax - xmin, ymax - ymin, zmax - zmin, 1.0), np.float32, order="C")
    )
    matrix[0:3, 3] = ((xmax + xmin) / 2.0, (ymax + ymin) / 2.0, (zmax + zmin) / 2.0)
    return matrix


class Transform:
    """
    Abstraction of a 4x4 model transformation matrix with hierarchy support.

    Supports translation, rotation (as quaternion), scaling, custom matrix, and parent-child relationships.
    """

    def __init__(
            self,
            bounds: Optional[TypingList[float]] = None,
            translation: Optional[TypingList[float]] = None,
            rotation: Optional[TypingList[float]] = None,
            scaling: Optional[TypingList[float]] = None,
            custom_matrix: Optional[np.ndarray] = None,
            parent: Optional["Transform"] = None,
    ):
        """
        Initialize a Transform object.

        Parameters
        ----------
        bounds : list of float, optional
            Bounding box as [xmin, xmax, ymin, ymax, zmin, zmax].
        translation : list of float, optional
            Translation vector [dx, dy, dz].
        rotation : list of float, optional
            Angle in radians and axis as [gamma, axis_x, axis_y, axis_z]. Read back, the attribute
            is the unit quaternion made of them, not the four numbers given.
        scaling : list of float, optional
            Scaling coefficients [sx, sy, sz].
        custom_matrix : np.ndarray, optional
            4x4 custom transformation matrix, or a dict of them for a time series.
        parent : Transform, optional
            Parent transform for hierarchy.
            Between the keys of a turning parent an object away from its pivot goes straight,
            not round: give the parent more keys for an arc.
        """
        # Validate and assign parameters
        self.bounds = bounds
        assert translation is None or len(translation) == 3
        self.translation = translation
        assert rotation is None or len(rotation) == 4
        self.rotation = rotation
        assert scaling is None or len(scaling) == 3
        self.scaling = scaling
        self.parent = parent
        self.drawables: TypingList[weakref.ref] = []
        self.children: TypingList[weakref.ref] = []
        self.parent_matrix = (
            parent.model_matrix if parent else np.identity(4, dtype=np.float32)
        )
        self.custom_matrix = (
            custom_matrix
            if custom_matrix is not None
            else np.identity(4, dtype=np.float32)
        )
        self.model_matrix = np.identity(4, dtype=np.float32)
        self._recompute_matrix()

    def __setattr__(self, key: str, value: Any) -> None:
        """Set attributes with conversion to ndarray where needed. Triggers matrix recomputation on update."""
        is_set = hasattr(self, key)  # == False in constructor
        # parameter canonicalization and some validation via reshaping
        if value is None:
            # Forbid None for critical transform fields that should always have valid values
            if key in _MATRICES:
                raise ValueError(
                    f"Cannot set {key} to None. These fields must have valid matrix values."
                )
            # Allow None for optional transform parameters (translation, rotation, scaling, bounds)
        elif key == "translation":
            # Ensure translation is a 3x1 column vector
            value = np.array(value, dtype=np.float32).reshape(3, 1)
        elif key == "rotation":
            # Convert rotation to quaternion, normalize, and ensure valid axis
            value = np.array(value, dtype=np.float32).reshape(4)
            angle = float(np.fmod(value[0], 2.0 * np.pi))
            if angle < 0.0:
                angle += 2.0 * np.pi
            half = angle / 2.0
            value[0] = np.cos(half)
            norm = np.linalg.norm(value[1:4])
            # sin(half), not sqrt(1 - w*w): w is stored as float32, cos(5e-5) rounds to 1.0
            # there, and the axis is then scaled to zero - an identity matrix for a real turn
            needed_norm = abs(np.sin(half))
            if abs(norm - needed_norm) > _epsilon:
                if norm < _epsilon:
                    raise ValueError(
                        "Norm of (x, y, z) part of quaternion too close to zero"
                    )
                value[1:4] = value[1:4] / norm * needed_norm
            # assert abs(np.linalg.norm(value) - 1.0) < _epsilon
        elif key == "scaling":
            # Ensure scaling is a 3-element vector
            value = np.array(value, dtype=np.float32).reshape(3)
        elif key in _MATRICES:
            # Ensure all matrices are 4x4
            value = _as_matrix(value)
        if key == "parent":
            self._change_parent(value)
        super().__setattr__(key, value)
        if is_set and key == "parent":
            super().__setattr__(
                "parent_matrix", np.identity(4, dtype=np.float32) if value is None else value.model_matrix
            )
        if is_set and key != "model_matrix":
            self._recompute_matrix()
            self._notify_dependants()

    def __repr__(self) -> str:
        return (f"Transform(bounds={self.bounds!r}, translation={self.translation!r}, "
                f"rotation={self.rotation!r}, scaling={self.scaling!r})")

    def _recompute_matrix(self) -> None:
        """Recompute the model matrix from all transform parameters."""
        # this method shouldn't modify any fields except self.model_matrix
        if self.bounds is None or len(self.bounds) == 0:
            fit_matrix = np.identity(4)
        else:
            if len(self.bounds) == 6:
                xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
            elif len(self.bounds) == 4:
                xmin, xmax, ymin, ymax = self.bounds
                zmin, zmax = -0.5, 0.5
            elif len(self.bounds) == 2:
                # 1-D bounds for a 2D strip - why not?
                xmin, xmax = self.bounds
                ymin, ymax, zmin, zmax = -0.5, 0.5, -0.5, 0.5
            else:
                raise ValueError(
                    f"Wrong size of bounds array ({self.bounds}), should be 4 for 2D or 6 for 3D bounds."
                )
            fit_matrix = get_bounds_fit_matrix(xmin, xmax, ymin, ymax, zmin, zmax)
        # Build translation matrix
        if self.translation is not None:
            translation_matrix = np.vstack(
                (
                    np.hstack(
                        (np.identity(3), np.array(self.translation).reshape(3, 1))
                    ),
                    np.array([0.0, 0.0, 0.0, 1.0]).reshape(1, 4),
                )
            )
        else:
            translation_matrix = np.identity(4)
        # Build rotation matrix from quaternion
        if self.rotation is not None:
            a, b, c, d = self.rotation
            rotation_matrix = np.array(
                [
                    [
                        a * a + b * b - c * c - d * d,
                        2 * (b * c - a * d),
                        2 * (b * d + a * c),
                        0.0,
                    ],
                    [
                        2 * (b * c + a * d),
                        a * a - b * b + c * c - d * d,
                        2 * (c * d - a * b),
                        0.0,
                    ],
                    [
                        2 * (b * d - a * c),
                        2 * (c * d + a * b),
                        a * a - b * b - c * c + d * d,
                        0.0,
                    ],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
        else:
            rotation_matrix = np.identity(4)
        # Build scaling matrix - kept as if/else to match the rotation block above,
        # whose multi-line branch cannot become a ternary
        # float64 by name: NumPy 2.6 warns that np.append will stop choosing it for float32
        if self.scaling is not None:
            scaling_matrix = np.diag(np.append(np.asarray(self.scaling, dtype=np.float64), 1.0))
        else:
            scaling_matrix = np.identity(4)

        local = reduce(np.dot, [translation_matrix, rotation_matrix, scaling_matrix, fit_matrix])

        def matrix_at(time):
            return reduce(
                np.dot, [_matrix_at(self.parent_matrix, time), local, _matrix_at(self.custom_matrix, time)]
            )

        # keyed by time value: "1" of one series and 1.0 of the other are the same moment
        keys = {
            float(key): key
            for matrix in (self.parent_matrix, self.custom_matrix) if isinstance(matrix, dict)
            for key in matrix
        }

        self.model_matrix = (
            {keys[time]: matrix_at(keys[time]) for time in sorted(keys)} if keys else matrix_at(None)
        )

    def _change_parent(self, parent: Optional["Transform"]) -> None:
        """Move from the children of the current parent to those of the new one."""
        above = parent
        while above is not None:
            if above is self:
                raise ValueError("A Transform cannot be its own ancestor")
            above = above.parent

        current = getattr(self, "parent", None)
        if current is not None:
            current.children[:] = [ref for ref in current.children if ref() is not self]
        if parent is not None:
            parent._add_child(self)

    def _add_child(self, transform: "Transform") -> None:
        self.children.append(weakref.ref(transform))

    def add_drawable(self, drawable: Any) -> None:
        """Register a Drawable to have its model_matrix overwritten after changes to the transform or its parent."""
        if not any(ref() is drawable for ref in self.drawables):
            self.drawables.append(weakref.ref(drawable))

    def remove_drawable(self, drawable: Any) -> None:
        """Stop overwriting the model_matrix of a Drawable, which keeps the one it has."""
        self.drawables[:] = [ref for ref in self.drawables if ref() is not drawable]

    def parent_updated(self) -> None:
        """Read updated parent transform matrix and update own model_matrix.

        This method should be normally only called by parent Transform to notify its children.
        """
        if self.parent is not None:
            self.parent_matrix = self.parent.model_matrix
        self._recompute_matrix()
        self._notify_dependants()

    def _notify_dependants(self) -> None:
        extant_children = []
        for child_ref in self.children:
            child = child_ref()
            if child is not None:
                child.parent_updated()
                extant_children.append(child_ref)
        self.children[:] = extant_children

        extant_drawables = []
        for drawable_ref in self.drawables:
            drawable = drawable_ref()
            if drawable is not None:
                drawable.model_matrix = self.model_matrix
                extant_drawables.append(drawable_ref)
        self.drawables[:] = extant_drawables


def process_transform_arguments(drawable: Any, **kwargs: Any) -> Any:
    """Create a Transform to apply to a drawable.

    Parameters
    ----------
    drawable : object
        Drawable object.
    **kwargs
        transform : Transform
            Existing Trasnform to be (re-)used on the drawable.
        xmin : float
            Lower bound in x dimsension.
        xmax : float
            Upper bound in x dimsension.
        ymin : float
            Lower bound in y dimsension.
        ymax : float
            Upper bound in y dimsension.
        zmin : float
            Lower bound in z dimsension.
        zmax : float
            Upper bound in z dimsension.
        bounds: array_like
            Dimensions bounds taking precedence over separate bound arguments,
            [xmin, xmax, ymin, ymax, zmin, zmax] or [xmin, xmax, ymin, ymax].
        translation : array_like
            [tx, ty, tz] translation vector.
        rotation : array_like
            [gamme, rx, ry, rz] rotation vector (radians).
        scaling : array_like
            [sx, sy, sz] scaling coefficients.
        model_matrix : ndarray or dict
            Matrix of numbers, or a dict of them for a time series.
            Must have four columns.

    Returns
    -------
    Drawable
        Transformed Drawable.

    Raises
    ------
    ValueError
        Provided transform argument is not a Transform object.
    TypeError
        An argument none of the above, a misspelled one for example.
    """
    unknown = sorted(set(kwargs) - {"transform", "bounds", *_PLACEMENT})
    if unknown:
        raise TypeError("unexpected keyword argument(s): %s" % ", ".join(unknown))

    if "transform" in kwargs:
        ignored = [name for name in ("bounds", *_PLACEMENT) if kwargs.get(name) is not None]
        if ignored:
            warnings.warn("transform is given, so these are ignored: %s" % ", ".join(ignored), stacklevel=3)

        transform = kwargs["transform"]
        if not isinstance(transform, Transform):
            raise ValueError("Provided transform argument is not a Transform object")
    else:
        separate_bounds = [
            kwargs.get("xmin", -0.5),
            kwargs.get("xmax", 0.5),
            kwargs.get("ymin", -0.5),
            kwargs.get("ymax", 0.5),
            kwargs.get("zmin", -0.5),
            kwargs.get("zmax", 0.5),
        ]

        transform_kwargs = {
            "bounds": kwargs.get("bounds", separate_bounds),
            "translation": kwargs.get("translation"),
            "rotation": kwargs.get("rotation"),
            "scaling": kwargs.get("scaling"),
            "custom_matrix": kwargs.get("model_matrix"),
        }
        transform = Transform(**transform_kwargs)

    transform.parent_updated()
    drawable.transform = transform

    return drawable


def transform(
        bounds: Optional[TypingList[float]] = None,
        translation: Optional[TypingList[float]] = None,
        rotation: Optional[TypingList[float]] = None,
        scaling: Optional[TypingList[float]] = None,
        custom_matrix: Optional[np.ndarray] = None,
        parent: Optional[Transform] = None,
) -> Transform:
    """Return a Transform object.

    Parameters
    ----------
    bounds: array_like, optional
            Dimensions bounds taking precedence over separate bound arguments, by default None.
            [xmin, xmax, ymin, ymax, zmin, zmax] or [xmin, xmax, ymin, ymax].
    translation : array_like, optional
        [tx, ty, tz] translation vector, by default None.
    rotation : array_like, optional
        [gamme, rx, ry, rz] rotation vector (radians), by default None.
    scaling : array_like, optional
        [sx, sy, sz] scaling coefficients, by default None.
    custom_matrix : _type_, optional
        Matrix of numbers, by default None.
        Must have four columns.
    parent : Transform, optional
        Optional parent transform, by default None.

    Returns
    -------
    Transform
        Transform object.
    """
    return Transform(bounds, translation, rotation, scaling, custom_matrix, parent)
