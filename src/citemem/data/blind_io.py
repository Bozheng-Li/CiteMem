"""The writer boundary only accepts a versioned allowlist of structural fields."""

from dataclasses import fields
from citemem.schemas import NormalizedTurn


def anonymous_session_id(index):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid session index")
    return f"S{index:04d}"


def blind_turns(row):
    if set(row) != {"conversation_id", "turns"} or not isinstance(row["turns"], list):
        raise ValueError("Unexpected blind record fields")
    keys = {f.name for f in fields(NormalizedTurn)}
    result = []
    previous = -1
    ordinal = 0
    for value in row["turns"]:
        if set(value) != keys or value["conversation_id"] != row["conversation_id"]:
            raise ValueError("Unexpected blind turn fields or history")
        if value["speaker"] not in {"user", "assistant", "system", "document"}:
            raise ValueError("Unknown speaker")
        index = value["session_index"]
        sid = anonymous_session_id(index)
        if index != previous:
            if index < previous:
                raise ValueError("Blind sessions out of order")
            previous, ordinal = index, 0
        if value["session_id"] != sid or value["turn_id"] != f"{sid}::t{ordinal:04d}":
            raise ValueError(
                "Expected v2.1 anonymous session and turn IDs. Re-export the blind input."
            )
        ordinal += 1
        result.append(NormalizedTurn(**value))
    return result
