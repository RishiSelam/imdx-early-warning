import socket

_original_socketpair = socket.socketpair


def _retry_socketpair(*args, **kwargs):
    for _ in range(30):
        try:
            return _original_socketpair(*args, **kwargs)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 10013:
                raise

    raise RuntimeError("Windows repeatedly blocked socketpair port allocation")


socket.socketpair = _retry_socketpair