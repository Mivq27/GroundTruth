"""Bounded visibility-graph A* in the gantry's horizontal configuration space."""

from heapq import heappop, heappush
from math import dist


def clear_segment(start, end, rectangles) -> bool:
    for low, high in rectangles:
        enter, leave = 0., 1.
        for origin, target, minimum, maximum in zip(start, end, low, high, strict=True):
            delta = target - origin
            if abs(delta) < 1e-10:
                if not minimum <= origin <= maximum:
                    break
            else:
                first, last = sorted(((minimum - origin) / delta, (maximum - origin) / delta))
                enter, leave = max(enter, first), min(leave, last)
                if enter > leave:
                    break
        else:
            return False
    return True


def visibility_path(start, goal, rectangles, bounds, *, turn_bias=0.):
    """Search only endpoints and corners of the inflated obstacle boxes."""
    corners = (
        (x, y) for (lx, ly), (hx, hy) in rectangles
        for x in (lx - .001, hx + .001) for y in (ly - .001, hy + .001)
    )
    nodes = [start, goal, *(
        node for node in dict.fromkeys(corners)
        if all(lo <= coordinate <= hi for coordinate, (lo, hi) in zip(node, bounds, strict=True))
        and clear_segment(node, node, rectangles)
    )]
    if not all(clear_segment(node, node, rectangles) for node in nodes[:2]):
        return ()
    frontier = [(dist(start, goal), 0., 0)]
    costs = {0: 0.}
    parent = {}
    while frontier:
        _, travel, current = heappop(frontier)
        if travel != costs[current]:
            continue
        if current == 1:
            route = [nodes[1]]
            while current:
                current = parent[current]
                route.append(nodes[current])
            return tuple(reversed(route))
        for index, node in enumerate(nodes):
            if index == current:
                continue
            step = dist(nodes[current], node)
            updated = travel + step * (1 + turn_bias * (node[1] - start[1])) + .005
            if updated < costs.get(index, float("inf")) and clear_segment(nodes[current], node, rectangles):
                costs[index] = updated
                parent[index] = current
                # Lower bound on the remaining distance for either Y bias.
                heuristic = dist(node, goal) * (1 - abs(turn_bias))
                heappush(frontier, (updated + heuristic, updated, index))
    return ()
