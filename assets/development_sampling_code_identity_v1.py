"""Stable CPython 3.9 code-content keys; no module execution or authority."""
import struct
import types

def _stable_code_key(code):
    """Compare content, including locations; immutable reference sharing is irrelevant."""
    nodes = 0
    size = 0
    def value(item, depth):
        nonlocal nodes, size
        nodes += 1
        if depth > 64 or nodes > 100000:
            raise ValueError("Code-content traversal budget")
        kind = type(item)
        if item is None:
            return ("none",)
        if item is Ellipsis:
            return ("ellipsis",)
        if kind is bool:
            return ("bool", item)
        if kind is int:
            size += max(1, (item.bit_length()+7)//8)
            result = ("int", item)
        elif kind is float:
            result = ("float", struct.pack("!d", item))
            size += 8
        elif kind is complex:
            result = ("complex", struct.pack("!dd", item.real, item.imag))
            size += 16
        elif kind in (str, bytes):
            size += len(item.encode("utf8", "surrogatepass")) if kind is str else len(item)
            result = ("str" if kind is str else "bytes", item)
        elif kind in (tuple, frozenset):
            children = tuple(value(part, depth+1) for part in item)
            result = ("tuple", children) if kind is tuple else ("frozenset", tuple(sorted(children)))
        elif kind is types.CodeType:
            result = ("code", tuple(value(getattr(item, name), depth+1) for name in (
                "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
                "co_stacksize", "co_flags", "co_code", "co_consts", "co_names", "co_varnames",
                "co_filename", "co_name", "co_firstlineno", "co_lnotab", "co_freevars", "co_cellvars")))
        else:
            raise ValueError("Unsupported compiled constant type: "+kind.__name__)
        if size > 4 << 20:
            raise ValueError("Code-content byte budget")
        return result
    if type(code) is not types.CodeType:
        raise ValueError("Original CodeType required")
    return value(code, 0)

