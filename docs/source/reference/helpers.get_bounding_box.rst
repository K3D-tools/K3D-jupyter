.. _get_bounding_box:

================
get_bounding_box
================

.. autofunction:: k3d.helpers.get_bounding_box

--------
Examples
--------

Set boundary
^^^^^^^^^^^^

.. code-block:: python3

    import k3d
    import numpy as np

    # scale by 2 and move by 1 along x
    model_matrix = np.array([[2, 0, 0, 1],
                             [0, 2, 0, 0],
                             [0, 0, 2, 0],
                             [0, 0, 0, 1]])

    box = k3d.helpers.get_bounding_box(model_matrix, boundary=[-3, 3, -1, 1, 0, 5])

    """
    array([-5.,  7., -2.,  2.,  0., 10.])
    """

No set boundaries
^^^^^^^^^^^^^^^^^

.. code-block:: python3

    import k3d
    import numpy as np

    model_matrix = np.identity(4)

    box = k3d.helpers.get_bounding_box(model_matrix)

    """
    array([-0.5,  0.5, -0.5,  0.5, -0.5,  0.5])
    """