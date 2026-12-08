Regularisation Parameters
=========================
alpha
-----
How much to regularise the forces.
This is the most important parameter of the regularisation step.

A **low alpha** value results in a good fit of the measured
deformations but can lead to more higher forces and thus increases the chance to obtain spurious forces that only explain
the measurement noise from measuring the displacement field.

A **high alpha** value makes the regularisation procedure focus more on obtaining small
forces then to match the measured deformation field well. This can lead to a weak force field.

In the GUI, alpha is normalised for mesh size in both Classic and Surface modes.

.. figure:: images/parameters/different_alphas.png

step size
---------
The step size of one regularisation step. In case everything would be completely linear without material or geometrical
non-linearities, a stepper of 1 would result in a perfect fit within one iteration. Small stepper values increase the
number of iterations needed to find a solution.

max iterations
--------------
The maximum number of iterations after which to stop the fitting procedure if the rel. conv. crit. did not terminate the
iteration earlier.

rel. conv. crit.
----------------
Stops fitting when the relative standard deviations of the displacement error and weighted force penalty
over the last 15 updates both fall below this value. This stopping rule applies to both Classic and Surface fits.

prev_t_as_start
---------------
Optional for time lapse series: If enabled, the deformation field of the previous time step is used as the starting point 
for the force reconstruction of the following time step. This can be useful for force reconstruction of spheroids and organoids
that gradually increase their force over time. Here the option can speed up the convergence process by a factor of 5-50.

Surface regularisation
----------------------
Uses a segmented cell stain to regularise forces at the cell surface and suppress forces in the surrounding matrix.
Select the cell channel and check **preview segmentation** before calculating forces.
Threshold method, factor and smoothing adjust the segmentation; dilation expands the selected surface nodes.

Surface tractions
~~~~~~~~~~~~~~~~~

Completed Surface fits also save traction in Pa on the segmented interface.
In the **Forces** tab, click the **Forces** button to cycle through traction
magnitude, signed normal traction, tangential magnitude and force arrows.
The colorbar identifies the active traction component. In the **Forces** tab
and the deformation views, **Seg.**
cycles through the segmented surface, FEM surface nodes and hidden.
Older results with a saved node mask can show the nodes. When **Tractions**
is active, **Seg.** cycles through colored triangles with translucent gray
unassigned triangles, colored FEM nodes, and colored triangles with the
unassigned area hidden. Use **Forces/Tractions** to cycle back to the force arrows.
The outward normal points from the cell into the gel.
The area integral recovers the assigned cell-on-gel force in N.

The arrays are stored under ``result.solvers[frame].mesh.surface_tractions``,
including triangle areas in m², outward unit normals and traction components.
An archive with these fields uses result format 1.10 and needs a reader that
supports that version. Results without these fields retain format 1.9.
The current reader also opens older results.

Additional surface images
~~~~~~~~~~~~~~~~~~~~~~~~~
Use **Add local images…** in the cell-channel menu to load a separate 3D stack or a matching time series.
One stack can also be used for all time points. For a different zoom, uncheck **Use original voxel size**
and enter the new sizes; image centres must match.
