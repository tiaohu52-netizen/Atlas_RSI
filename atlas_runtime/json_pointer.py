"""RFC 6901 lookups in measured JSON data."""


def parts(pointer):
    if not isinstance(pointer,str) or pointer and not pointer.startswith("/"):
        raise ValueError("use a JSON pointer for each binding")
    if any(p and p[0] not in "01" or not p for p in pointer.split("~")[1:]):
        raise ValueError("invalid JSON pointer escape")
    return [p.replace("~1","/").replace("~0","~") for p in pointer[1:].split("/")] if pointer else []


def index(key):
    if not key or not key.isascii() or not key.isdigit() or key!="0" and key.startswith("0"):
        raise ValueError("invalid JSON array index")
    return int(key)


def get(value, path):
    for key in path:
        value = value[index(key)] if isinstance(value,list) else value[key]
    return value
