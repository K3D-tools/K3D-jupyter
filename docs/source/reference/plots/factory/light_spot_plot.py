import k3d


def generate():
    floor = k3d.mesh([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [[0, 1, 2], [0, 2, 3]],
                     color=0xcccccc, roughness=0.8)
    ball = k3d.points([[0, 0, 0.6]], point_size=1.2, shader='mesh', color=0xe04040)

    spot = k3d.light('spot', position=[1.5, -1.0, 2.5], target=[0, 0, 0.3],
                     intensity=30, angle=25, penumbra=0.3, color=0xffd9a0)

    plot = k3d.plot(lighting=0.3, grid_visible=False)
    plot += floor
    plot += ball
    plot += spot

    plot.snapshot_type = 'inline'
    return plot.get_snapshot()
