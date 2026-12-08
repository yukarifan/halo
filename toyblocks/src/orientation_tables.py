"""Canonical 24-state cube orientation tables extracted directly from allenai/toyblocks-data.

All 24 orientations (o1..o24), 96 flip transitions (left, right, forward, backward),
48 yaw rotations (cw, ccw), and face descriptors (up, front, align) are invariant
across Easy, Medium, and Hard subsets.
"""

from __future__ import annotations

from collections import deque

FLIP_DIRECTIONS = ("left", "right", "forward", "backward")
ROTATE_DIRECTIONS = ("cw", "ccw")

RAW_FLIP_DIR_MAP: dict[str, str] = {
    "left_flip": "left",
    "right_flip": "right",
    "forward": "forward",
    "backward": "backward",
    "left": "left",
    "right": "right",
}

ORI_FACES: dict[str, dict[str, str]] = {
    "o1": {
        "up": "one",
        "front": "three",
        "align": "front"
    },
    "o2": {
        "up": "one",
        "front": "five",
        "align": "left"
    },
    "o3": {
        "up": "one",
        "front": "four",
        "align": "back"
    },
    "o4": {
        "up": "one",
        "front": "six",
        "align": "right"
    },
    "o5": {
        "up": "three",
        "front": "two",
        "align": "front"
    },
    "o6": {
        "up": "three",
        "front": "five",
        "align": "left"
    },
    "o7": {
        "up": "three",
        "front": "one",
        "align": "back"
    },
    "o8": {
        "up": "three",
        "front": "six",
        "align": "right"
    },
    "o9": {
        "up": "two",
        "front": "four",
        "align": "back"
    },
    "o10": {
        "up": "two",
        "front": "five",
        "align": "right"
    },
    "o11": {
        "up": "two",
        "front": "three",
        "align": "front"
    },
    "o12": {
        "up": "two",
        "front": "six",
        "align": "left"
    },
    "o13": {
        "up": "four",
        "front": "one",
        "align": "back"
    },
    "o14": {
        "up": "four",
        "front": "five",
        "align": "right"
    },
    "o15": {
        "up": "four",
        "front": "two",
        "align": "front"
    },
    "o16": {
        "up": "four",
        "front": "six",
        "align": "left"
    },
    "o17": {
        "up": "five",
        "front": "two",
        "align": "front"
    },
    "o18": {
        "up": "five",
        "front": "four",
        "align": "left"
    },
    "o19": {
        "up": "five",
        "front": "one",
        "align": "back"
    },
    "o20": {
        "up": "five",
        "front": "three",
        "align": "right"
    },
    "o21": {
        "up": "six",
        "front": "one",
        "align": "back"
    },
    "o22": {
        "up": "six",
        "front": "four",
        "align": "right"
    },
    "o23": {
        "up": "six",
        "front": "two",
        "align": "front"
    },
    "o24": {
        "up": "six",
        "front": "three",
        "align": "left"
    }
}

FLIP_NEXT: dict[str, dict[str, str]] = {
    "o1": {
        "backward": "o13",
        "forward": "o5",
        "left": "o20",
        "right": "o24"
    },
    "o2": {
        "backward": "o21",
        "forward": "o17",
        "left": "o14",
        "right": "o6"
    },
    "o3": {
        "backward": "o7",
        "forward": "o15",
        "left": "o22",
        "right": "o18"
    },
    "o4": {
        "backward": "o19",
        "forward": "o23",
        "left": "o8",
        "right": "o16"
    },
    "o5": {
        "backward": "o1",
        "forward": "o9",
        "left": "o17",
        "right": "o23"
    },
    "o6": {
        "backward": "o24",
        "forward": "o18",
        "left": "o2",
        "right": "o10"
    },
    "o7": {
        "backward": "o11",
        "forward": "o3",
        "left": "o21",
        "right": "o19"
    },
    "o8": {
        "backward": "o20",
        "forward": "o22",
        "left": "o12",
        "right": "o4"
    },
    "o9": {
        "backward": "o5",
        "forward": "o13",
        "left": "o18",
        "right": "o22"
    },
    "o10": {
        "backward": "o23",
        "forward": "o19",
        "left": "o6",
        "right": "o14"
    },
    "o11": {
        "backward": "o15",
        "forward": "o7",
        "left": "o24",
        "right": "o20"
    },
    "o12": {
        "backward": "o17",
        "forward": "o21",
        "left": "o16",
        "right": "o8"
    },
    "o13": {
        "backward": "o9",
        "forward": "o1",
        "left": "o19",
        "right": "o21"
    },
    "o14": {
        "backward": "o22",
        "forward": "o20",
        "left": "o10",
        "right": "o2"
    },
    "o15": {
        "backward": "o3",
        "forward": "o11",
        "left": "o23",
        "right": "o17"
    },
    "o16": {
        "backward": "o18",
        "forward": "o24",
        "left": "o4",
        "right": "o12"
    },
    "o17": {
        "backward": "o2",
        "forward": "o12",
        "left": "o15",
        "right": "o5"
    },
    "o18": {
        "backward": "o6",
        "forward": "o16",
        "left": "o3",
        "right": "o9"
    },
    "o19": {
        "backward": "o10",
        "forward": "o4",
        "left": "o7",
        "right": "o13"
    },
    "o20": {
        "backward": "o14",
        "forward": "o8",
        "left": "o11",
        "right": "o1"
    },
    "o21": {
        "backward": "o12",
        "forward": "o2",
        "left": "o13",
        "right": "o7"
    },
    "o22": {
        "backward": "o8",
        "forward": "o14",
        "left": "o9",
        "right": "o3"
    },
    "o23": {
        "backward": "o4",
        "forward": "o10",
        "left": "o5",
        "right": "o15"
    },
    "o24": {
        "backward": "o16",
        "forward": "o6",
        "left": "o1",
        "right": "o11"
    }
}

YAW_NEXT: dict[str, dict[str, str]] = {
    "o1": {
        "ccw": "o4",
        "cw": "o2"
    },
    "o2": {
        "ccw": "o1",
        "cw": "o3"
    },
    "o3": {
        "ccw": "o2",
        "cw": "o4"
    },
    "o4": {
        "ccw": "o3",
        "cw": "o1"
    },
    "o5": {
        "ccw": "o8",
        "cw": "o6"
    },
    "o6": {
        "ccw": "o5",
        "cw": "o7"
    },
    "o7": {
        "ccw": "o6",
        "cw": "o8"
    },
    "o8": {
        "ccw": "o7",
        "cw": "o5"
    },
    "o9": {
        "ccw": "o12",
        "cw": "o10"
    },
    "o10": {
        "ccw": "o9",
        "cw": "o11"
    },
    "o11": {
        "ccw": "o10",
        "cw": "o12"
    },
    "o12": {
        "ccw": "o11",
        "cw": "o9"
    },
    "o13": {
        "ccw": "o16",
        "cw": "o14"
    },
    "o14": {
        "ccw": "o13",
        "cw": "o15"
    },
    "o15": {
        "ccw": "o14",
        "cw": "o16"
    },
    "o16": {
        "ccw": "o15",
        "cw": "o13"
    },
    "o17": {
        "ccw": "o20",
        "cw": "o18"
    },
    "o18": {
        "ccw": "o17",
        "cw": "o19"
    },
    "o19": {
        "ccw": "o18",
        "cw": "o20"
    },
    "o20": {
        "ccw": "o19",
        "cw": "o17"
    },
    "o21": {
        "ccw": "o24",
        "cw": "o22"
    },
    "o22": {
        "ccw": "o21",
        "cw": "o23"
    },
    "o23": {
        "ccw": "o22",
        "cw": "o24"
    },
    "o24": {
        "ccw": "o23",
        "cw": "o21"
    }
}


def format_ori(ori: str) -> str:
    """Format orientation code with human-readable cube faces, e.g. o17 (up=four, front=five, align=right)."""
    info = ORI_FACES.get(ori)
    if info is None:
        return ori
    return f"{ori} (up={info['up']}, front={info['front']}, align={info['align']})"


def apply_flip(ori: str, direction: str) -> str:
    d = RAW_FLIP_DIR_MAP.get(direction, direction)
    if ori not in FLIP_NEXT or d not in FLIP_NEXT[ori]:
        raise ValueError(f"Invalid flip transition: ori={ori!r}, direction={direction!r}")
    return FLIP_NEXT[ori][d]


def apply_rotate(ori: str, direction: str) -> str:
    if ori not in YAW_NEXT or direction not in YAW_NEXT[ori]:
        raise ValueError(f"Invalid rotate transition: ori={ori!r}, direction={direction!r}")
    return YAW_NEXT[ori][direction]


def shortest_reorient_path(start_ori: str, target_oris: set[str]) -> list[tuple[str, str]]:
    """BFS shortest sequence of (skill, direction) to reach any target orientation."""
    if start_ori in target_oris:
        return []
    q: deque[tuple[str, list[tuple[str, str]]]] = deque([(start_ori, [])])
    visited = {start_ori}
    while q:
        cur, path = q.popleft()
        for d in FLIP_DIRECTIONS:
            nxt = FLIP_NEXT[cur][d]
            if nxt in target_oris:
                return path + [("flip", d)]
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, path + [("flip", d)]))
        for d in ROTATE_DIRECTIONS:
            nxt = YAW_NEXT[cur][d]
            if nxt in target_oris:
                return path + [("rotate", d)]
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, path + [("rotate", d)]))
    raise ValueError(f"No path from {start_ori} to {target_oris}")
