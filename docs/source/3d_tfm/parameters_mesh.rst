Create Finite Element Mesh
==========================
reference stack
~~~~~~~~~~~~~~~
This parameter can have values depending on the type of experiment. If the experiment has a
specified reference stack (with the relaxed cell) the appropriate option will be:

    - reference stack

If the measurement is a time series, it is also possible to set a single time point as the reference state 
(e.g. after cell seeding or relaxation) using the "reference stack" option. Further options are to calculate the 
deformations and forces beetween consecutive stacks at each time step ("next"), or to locally accumulate the 
deformations over time at each voxel and calculate the cumulated forces at each time step ("cumul."). Furthermore, if 
the matrix is in an undeformed state for most of the time (e.g. moving cells imaged over a long periods of time), 
the median state over subsequent stacks can be calculated and used as a reference stack ("median"). 
 
    - reference stack
    - next
    - median
    - cumul.
    

mesh element size
~~~~~~~~~~~~~~~~~
The element size for the mesh to which the mesh from the PIV step will be interpolated.
Smaller element sizes will produce a finer mesh, which will capture more detail of the deformation field, but will take longer to 
calculate in the Fit Forces step. To reduce the loss of information when interpolating to a new mesh, it may 
be beneficial to use the same mesh size as the final mesh or an integral multiple of it.

.. figure:: images/parameters/mesh_size.png


mesh size same
~~~~~~~~~~~~~~
Whether to use the same mesh size as the piv mesh. If unchecked, a custom mesh size can be specified. Smaller mesh sizes
then the PIV mesh would cut off information. Larger mesh sizes can be good if the piv mesh is very small and the spatial
decay of the deformation field is not well captured. Larger mesh sizes can lead to more accurate force reconstructions.

.. figure:: images/parameters/mesh_total_size.png

2D deformation exclusion masks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Enable **use 2D exclusion mask** to exclude selected regions from the target deformations.
Nonzero mask pixels exclude the full Z column. Use one 2D image for all time points or a matching image series.
In Python, pass the mask with ``ignore_mask_2d``.

Fixed boundaries
~~~~~~~~~~~~~~~~
Use **Fixed boundaries…** to clamp selected outer faces of the solver mesh,
for example the face at a coverslip with bonded collagen. Choose the mesh
dimensions first and use the PIV preview to check the location of each face.
The selection applies the next time you interpolate the mesh.

Selected face nodes are held at zero displacement in all three directions.
Saenopy saves their reactions in ``solver.mesh.forces_border``.
This field also contains other border forces. Use the fixed-node mask
``~solver.mesh.movable`` to select reactions from the fixed walls.

In Python, pass the face names in ``mesh_parameters["fixed_boundaries"]``,
for example ``["z_min"]`` or ``["z_min", "x_max"]``. Omit the option for
the default mesh with movable boundary nodes.
