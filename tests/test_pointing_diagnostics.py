from jarvis.perception.geometry import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_TIP,
    RING_MCP,
    RING_TIP,
    WRIST,
    pointing_geometry,
    pointing_rejection_reason,
)
from jarvis.perception.types import UvPoint


def pointing_hand() -> list[UvPoint]:
    points = [UvPoint(0.5, 0.5) for _ in range(21)]
    points[WRIST] = UvPoint(0.5, 0.82)
    points[INDEX_MCP] = UvPoint(0.45, 0.6)
    points[6] = UvPoint(0.44, 0.48)
    points[7] = UvPoint(0.43, 0.38)
    points[INDEX_TIP] = UvPoint(0.42, 0.25)
    for mcp, tip, x in (
        (MIDDLE_MCP, MIDDLE_TIP, 0.50),
        (RING_MCP, RING_TIP, 0.55),
        (PINKY_MCP, PINKY_TIP, 0.60),
    ):
        points[mcp] = UvPoint(x, 0.62)
        points[mcp + 1] = UvPoint(x + 0.03, 0.61)
        points[mcp + 2] = UvPoint(x - 0.02, 0.65)
        points[tip] = UvPoint(x, 0.67)
    return points


def test_rejection_reason_agrees_with_pointing_geometry() -> None:
    points = pointing_hand()
    assert pointing_geometry(points)[0]
    assert pointing_rejection_reason(points) is None


def test_rejection_reason_names_failed_gate() -> None:
    points = pointing_hand()
    # Straight middle finger alongside the index: two fingers out.
    points[MIDDLE_MCP + 1] = UvPoint(0.50, 0.50)
    points[MIDDLE_MCP + 2] = UvPoint(0.50, 0.38)
    points[MIDDLE_TIP] = UvPoint(0.50, 0.26)
    assert not pointing_geometry(points)[0]
    assert pointing_rejection_reason(points) == "middle_extended"

    short = pointing_hand()
    short[6] = UvPoint(0.45, 0.58)
    short[7] = UvPoint(0.45, 0.57)
    short[INDEX_TIP] = UvPoint(0.45, 0.56)
    assert pointing_rejection_reason(short) == "index_too_short"
    assert pointing_rejection_reason(points[:5]) == "incomplete_hand"


def test_foreshortened_index_still_counts_as_pointing() -> None:
    # Index length about 0.7 palm widths: rejected by the old 0.80 gate.
    points = pointing_hand()
    points[6] = UvPoint(0.447, 0.55)
    points[7] = UvPoint(0.444, 0.50)
    points[INDEX_TIP] = UvPoint(0.442, 0.442)
    assert pointing_rejection_reason(points) is None
    assert pointing_geometry(points)[0]
