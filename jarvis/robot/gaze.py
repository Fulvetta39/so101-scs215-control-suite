"""Look further down than the wrist alone can: the elbow adds the rest.

From the pose that faces the person the wrist has only about 30 degrees left,
too little to see the desk right in front of the arm.
"""

from __future__ import annotations

from .tictactoe import PLANAR, Geometry

TIP_MIN_M = 0.16  # the gripper (with a pen) stays above things standing on the desk
MARGIN = 2.0  # units kept from a joint's limit
OURS_DEG = 3.0  # the elbow is still where we left it


class Gaze:
    def __init__(self, arm):
        self.arm = arm
        self._rest: float | None = None  # elbow position before we lowered it
        self._left: float | None = None  # and where we left it

    def pitch(self, pose: dict[str, float]) -> float:
        """How far down the camera is turned, in degrees from an arbitrary zero."""
        return sum(self.arm.to_degrees(j, pose[j]) for j in PLANAR)

    def split(self, offsets: dict[str, float]) -> dict[str, float]:
        """The same move, with a look down or up shared between wrist and elbow."""
        if "wrist_flex" not in offsets or "elbow_flex" in offsets or "shoulder_lift" in offsets:
            return offsets
        arm, now, flex = self.arm, self.arm.positions(), float(offsets["wrist_flex"])
        ours = self._left is not None and abs(arm.to_degrees("elbow_flex", now["elbow_flex"] - self._left)) < OURS_DEG
        elbow = 0.0
        if flex < 0 and ours:  # raise the elbow back before the wrist looks up
            lowered = max(0.0, arm.to_degrees("elbow_flex", now["elbow_flex"] - self._rest))
            elbow = -min(lowered, -flex)
        elif flex > 0:
            room = max(0.0, arm.to_degrees("wrist_flex", arm.settings.joint_limits["wrist_flex"][1] - MARGIN - now["wrist_flex"]))
            elbow = self._lowering(now, min(flex, room), flex - room)
            if elbow and not ours:
                self._rest = now["elbow_flex"]
        if not elbow:
            return {**offsets, "wrist_flex": min(flex, room)} if flex > 0 else offsets
        self._left = now["elbow_flex"] + arm.to_units("elbow_flex", elbow)
        return {**offsets, "wrist_flex": min(flex, room) if flex > 0 else flex - elbow, "elbow_flex": elbow}

    def _lowering(self, now: dict[str, float], wrist: float, wanted: float) -> float:
        """As much of `wanted` elbow degrees as keeps the gripper high enough."""
        arm, shape, done = self.arm, Geometry(self.arm.to_degrees), 0.0
        pose = {**now, "wrist_flex": now["wrist_flex"] + arm.to_units("wrist_flex", wrist)}
        top = arm.settings.joint_limits["elbow_flex"][1] - MARGIN
        while done < wanted:
            step = min(1.0, wanted - done)
            pose["elbow_flex"] = now["elbow_flex"] + arm.to_units("elbow_flex", done + step)
            if pose["elbow_flex"] > top or shape.tip(pose)[2] < TIP_MIN_M:
                break
            done += step
        return done
