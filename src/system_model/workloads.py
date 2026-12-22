import hashlib, json

T = 15.0


def seedof(*parts):
    return int.from_bytes(
        hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:4], "little"
    )
