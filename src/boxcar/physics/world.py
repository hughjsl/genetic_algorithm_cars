from Box2D import b2World

def make_world(gravity_y: float = -9.8):
    return b2World(gravity=(0.0, gravity_y), doSleep=True)
