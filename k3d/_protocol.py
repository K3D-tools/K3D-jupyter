from typing import Literal

__all__ = ["get_protocol", "switch_to_text_protocol", "switch_to_binary_protocol"]

ProtocolName = Literal["text", "binary"]

_protocol: ProtocolName = "binary"


def switch_to_text_protocol() -> None:
    """Send arrays base64-encoded inside JSON instead of as binary buffers.

    .. deprecated:: 3.0.0
        The anywidget transport carries binary buffers in every frontend, Google Colab
        included, so this fallback is never needed.
    """
    global _protocol

    import warnings

    warnings.warn(
        "switch_to_text_protocol() is deprecated since 3.0.0 - the binary "
        "protocol works everywhere, including Google Colab.",
        DeprecationWarning,
        stacklevel=2,
    )

    _protocol = "text"


def switch_to_binary_protocol() -> None:
    """Send arrays as binary buffers - the default. Undoes `switch_to_text_protocol`."""
    global _protocol

    _protocol = "binary"


def get_protocol() -> ProtocolName:
    """The protocol arrays are sent with: 'binary' (default) or 'text'."""
    global _protocol

    return _protocol
