"""3D click: the particle on the line of sight through the click, the nearest to the camera."""
import numpy as np

import viewer_io

# (z, row, col) as napari's 3D world; the camera looks down at 45 degrees towards +col
DOWN_45 = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2)


def test_deep_particle_under_a_tilted_view():
    # the click's plane point is at the surface; the particle 100 below it along the line of sight is not
    # under it on the map (col +100), the one at the plane point's map position but 100 deep is not on the line
    points = np.array([[-100.0, 0.0, 100.0], [-100.0, 0.0, 0.0]])
    assert viewer_io.nearest_on_ray(points, (0.0, 0.0, 0.0), DOWN_45, 1.0) == 0


def test_nearest_to_the_camera():
    points = np.array([[-200.0, 0.0, 200.0], [-50.0, 0.0, 50.0], [-120.0, 0.0, 120.0]])
    assert viewer_io.nearest_on_ray(points, (0.0, 0.0, 0.0), DOWN_45, 1.0) == 1


def test_tolerance_per_point_and_nothing_near():
    points = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 30.0]])
    assert viewer_io.nearest_on_ray(points, (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), np.array([2.0, 20.0])) is None
    assert viewer_io.nearest_on_ray(points, (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), np.array([4.0, 20.0])) == 0
    assert viewer_io.nearest_on_ray(np.empty((0, 3)), (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 1.0) is None
