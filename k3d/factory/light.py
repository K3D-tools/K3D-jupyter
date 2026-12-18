"""Factory function for light sources."""

from typing import Any, Optional, Tuple, Union
from typing import Dict as TypingDict
from typing import List as TypingList

from ..objects import Light
from ..transform import process_transform_arguments

ArrayLike = Union[TypingList, Tuple]


def light(
        light_type: str = "point",
        position: ArrayLike = (0, 0, 1),
        target: ArrayLike = (0, 0, 0),
        color: int = 0xFFFFFF,
        intensity: float = 1.0,
        distance: float = 0.0,
        decay: float = 2.0,
        angle: float = 30.0,
        penumbra: float = 0.0,
        radius: float = 0.0,
        width: float = 1.0,
        height: float = 1.0,
        circular: bool = False,
        visible_to_camera: bool = False,
        name: Optional[str] = None,
        group: Optional[str] = None,
        custom_data: Optional[TypingDict[str, Any]] = None,
        visible: bool = True,
        **kwargs: Any,
) -> Light:
    """
    Create a light source.

    Without lights K3D renders as it always has: the simple renderer with its fixed light rig,
    advanced and cinematic with the environment map. A light adds to that, in every renderer:

    - ``'point'`` shines from `position` in every direction,
    - ``'spot'`` shines from `position` towards `target` in a cone of half-angle `angle`,
    - ``'directional'`` shines along the direction from `position` to `target`, from infinitely
      far away, like the sun,
    - ``'area'`` is a `width` x `height` rectangle (or, with `circular`, the disk inscribed in it)
      at `position`, emitting towards `target`.

    The cinematic renderer traces all four exactly and samples them directly, so a light lights a
    scene the environment does not reach - a closed room, the inside of a box - and, unlike an
    emissive mesh, converges quickly. Area and spot lights with a `radius` have a surface, so
    smooth glass and metal show them as highlights.

    The simple and advanced renderers light meshes and surfaces with them as three.js does. Volumes,
    MIPs and 3D point impostors, which light themselves, take each light as a directional one from
    where it stands towards the middle of the scene, with its strength there.

    `intensity` is in three.js's physical units, so point, spot and area lights fall off with the
    square of the distance in scene units: a scene in millimetres needs a far stronger light than
    the same scene in metres. Lights are not scaled by the plot's `lighting`.

    .. versionadded:: 3.3.1

    Parameters
    ----------
    light_type : {'point', 'spot', 'directional', 'area'}, optional
        Kind of light. Default is 'point'.
    position : list, optional
        (x, y, z) of the light. Default is (0, 0, 1).
    target : list, optional
        (x, y, z) the spot, directional and area lights point at. Default is (0, 0, 0).
    color : int, optional
        Packed RGB color of the light. Default is 0xFFFFFF.
    intensity : float, optional
        Strength: candela for point and spot lights, lux for a directional light, nits for an
        area light. Default is 1.0.
    distance : float, optional
        Range of point and spot lights; 0 means no limit. Default is 0.0.
    decay : float, optional
        Falloff exponent of point and spot lights; 2 is physical. Default is 2.0.
    angle : float, optional
        Half-angle of a spot light's cone, in degrees [0, 90]. Default is 30.0.
    penumbra : float, optional
        Fraction [0, 1] of the spot cone over which it fades out. Default is 0.0.
    radius : float, optional
        Radius of a spot light's emitter, for soft shadows and visible highlights in the cinematic
        renderer. Default is 0.0.
    width : float, optional
        Width of an area light. Default is 1.0.
    height : float, optional
        Height of an area light. Default is 1.0.
    circular : bool, optional
        Whether an area light is the disk inscribed in its rectangle; cinematic only, the other
        renderers light with the rectangle. Default is False.
    visible_to_camera : bool, optional
        Whether the camera sees an area light's surface in the cinematic renderer; reflections and
        refractions show it either way. Default is False.
    name : str, optional
        A name of the object. Default is None.
    group : str, optional
        A name of a group. Default is None.
    custom_data : dict, optional
        An object with custom data attached to object. Default is None.
    visible : bool, optional
        Whether the light shines. Default is True.
    **kwargs
        translation, rotation, scaling, model_matrix, or transform - moving position and target,
        see :ref:`process_transform_arguments`.

    Returns
    -------
    Light
        The created Light object.

    Examples
    --------
    A softbox above and in front of the scene, seen in the reflections of glass:

    >>> plot += k3d.light('area', position=[0, -2, 3], target=[0, 0, 0],
    ...                   width=1.0, height=1.0, intensity=20)
    """
    return process_transform_arguments(
        Light(
            light_type=light_type,
            position=position,
            target=target,
            color=color,
            intensity=intensity,
            distance=distance,
            decay=decay,
            angle=angle,
            penumbra=penumbra,
            radius=radius,
            width=width,
            height=height,
            circular=circular,
            visible_to_camera=visible_to_camera,
            name=name,
            group=group,
            custom_data=custom_data,
            visible=visible,
        ),
        **kwargs,
    )
