from typing import Sequence
from Box2D import b2ChainShape, b2FixtureDef, b2_staticBody


def add_chain_ground(world,
                     x: Sequence[float],
                     y: Sequence[float],
                     *,
                     friction: float = 1.2,
                     restitution: float = 0.0,
                     y_offset: float = 0.0):
    """
    Create the ground as a chain shape, shifted up by y_offset meters.
    The chain's local vertices stay the same; we place the static body at (0, y_offset).
    """
    pts = [(float(px), float(py)) for px, py in zip(x, y)]
    ground = world.CreateStaticBody(
        position=(0.0, float(y_offset)),              # <--- vertical lift
        shapes=b2ChainShape(vertices=pts),
    )
    for f in ground.fixtures:
        f.friction = friction
        f.restitution = restitution
    return ground