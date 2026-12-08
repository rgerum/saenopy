import pyvista as pv
from pyvistaqt import QtInteractor
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from saenopy.solver import Solver


NORMAL_TRACTION_CMAP = LinearSegmentedColormap.from_list(
    "signed_normal_traction", ["#428ac1", "#3b6594", "#2f3542", "#97535c", "#cb6254"]
)


def getVectorFieldImage(self, use_fixed_contrast_if_available=False, use_2D=False):
    try:
        image = self.vtk_toolbar.show_image.value()
        if use_2D:
            image = 1
        if image and self.t_slider.value() < len(self.result.stacks):
            if getattr(self, "input_reference_stack", None) and self.input_reference_stack.value() and self.result.stack_reference:
                stack = self.result.stack_reference
            else:
                stack = self.result.stacks[self.t_slider.value()]
            if self.vtk_toolbar.channel_select.value() >= len(stack.channels):
                self.vtk_toolbar.channel_select.setValue(0)
                im = stack[:, :, :, self.z_slider.value(), 0]
            else:
                im = stack[:, :, :, self.z_slider.value(), self.vtk_toolbar.channel_select.value()]
            if self.vtk_toolbar.button_z_proj.value():
                z_range = [0, 5, 10, 1000][self.vtk_toolbar.button_z_proj.value()]
                start = np.clip(self.z_slider.value() - z_range, 0,
                                stack.shape[2])
                end = np.clip(self.z_slider.value() + z_range, 0, stack.shape[2])
                im = stack[:, :, :, start:end, self.vtk_toolbar.channel_select.value()]
                im = np.max(im, axis=3)

            if self.vtk_toolbar.contrast_enhance.value():
                if use_fixed_contrast_if_available and self.vtk_toolbar.contrast_enhance_values.value():
                    (min, max) = self.vtk_toolbar.contrast_enhance_values.value()
                else:
                    (min, max) = np.percentile(im, (1, 99))
                    self.vtk_toolbar.contrast_enhance_values.setValue((min, max))
                im = im.astype(np.float32) - min
                im = im.astype(np.float64) * 255 / (max - min)
                im = np.clip(im, 0, 255).astype(np.uint8)

            display_image = [im, stack.voxel_size, self.z_slider.value() - stack.shape[2] / 2]
            if self.vtk_toolbar.show_image.value() == 2:
                display_image[2] = -stack.shape[2] / 2
        else:
            display_image = None
    except FileNotFoundError:
        display_image = None
    return display_image

def _surface_node_spheres(points):
    """Draw FEM locations as spheres sized in the same units as the mesh."""
    from scipy.spatial import cKDTree

    spacing = 10.
    if len(points.points) > 1:
        distances, _ = cKDTree(points.points).query(points.points, k=2)
        spacing = float(np.median(distances[:, 1]))
    radius = max(spacing * .3, 1.)
    sphere = pv.Sphere(radius=radius, theta_resolution=16, phi_resolution=12)
    return points.glyph(geom=sphere, scale=False, orient=False)


def _draw_surface_nodes(plotter, obj, show_surface, *, show_preview_mesh=True, offset_um=None, opacity=1.):
    """Draw the surface-regularization nodes (``obj.cell_boundary_mask``) as
    cyan SPHERES, or remove them. Called from INSIDE showVectorField so it shares the
    same (deferred) render as the NaN dots -- that is why an earlier post-hoc overlay
    stayed invisible. Real spheres (not screen-space points) are used because the
    surface nodes sit right inside the dense arrow field, where small dots vanish."""
    try:
        plotter.remove_actor("surface_nodes")
        plotter.remove_actor("segmentation_surface")
    except Exception:
        pass
    if not show_surface or obj is None:
        return
    preview = getattr(obj, "_segmentation_preview", None)
    mask = getattr(obj, "cell_boundary_mask", None)
    if preview is not None:
        vertices, faces, mask = preview  # micrometres, same centered frame as FE nodes
        if show_preview_mesh:
            triangles = np.column_stack((np.full(len(faces), 3), faces)).ravel()
            plotter.add_mesh(pv.PolyData(vertices, triangles), color="cyan", opacity=.22,
                             show_scalar_bar=False, name="segmentation_surface", render=False)
    if mask is None:
        return
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    pts = np.asarray(obj.nodes)[mask] * 1e6      # µm, matching showVectorField
    if offset_um is not None:
        pts += offset_um
    plotter.add_mesh(_surface_node_spheres(pv.PolyData(pts)), color="cyan", opacity=opacity, show_scalar_bar=False,
                     name="surface_nodes", render=False)


def _draw_segmentation_surface(plotter, obj, *, offset_um=None, color="lightgray", opacity=.18):
    preview = getattr(obj, "_segmentation_preview", None)
    data = getattr(obj, "surface_tractions", None)
    if preview is not None:
        vertices_um, faces, _ = preview
    elif data is not None:
        vertices_um, faces = data["vertices_m"] * 1e6, data["faces"]
    else:
        return
    if offset_um is not None:
        vertices_um = vertices_um + offset_um
    surface = pv.PolyData.from_regular_faces(vertices_um, faces)
    plotter.add_mesh(surface, color=color, opacity=opacity, lighting=False, show_scalar_bar=False,
                     name="segmentation_surface", render=False)


def _draw_surface_tractions(plotter, data, component, *, nodes_m=None, scalebar_max=None, log_scale=False,
                            missing_color="lightgray", missing_opacity=.18):
    plotter.renderer.remove_actor("surface_tractions", render=False)
    if data is None or component is None:
        return
    # The traction map owns its linear range independently of the force glyphs.
    plotter.auto_value = None
    if component == "normal":
        values = data["normal_traction_pa"]
        title, colormap = "Normal traction (Pa)", NORMAL_TRACTION_CMAP
    else:
        if component == "tangential":
            values = data["tangential_magnitude_pa"]
            title = "Tangential traction (Pa)"
        else:
            values = np.linalg.norm(data["traction_pa"], axis=1)
            title = "Traction magnitude (Pa)"
        colormap = "viridis"
    maximum = scalebar_max
    if maximum is None or not np.isfinite(maximum) or maximum <= 0:
        magnitudes = np.abs(values[np.isfinite(values)])
        maximum = np.percentile(magnitudes, 99) if magnitudes.size else 0.
        if maximum <= 0:
            maximum = magnitudes.max(initial=0.) or 1.
    limits = (-maximum if component == "normal" else 0., maximum)
    colors = pv.LookupTable(cmap=colormap, scalar_range=limits, nan_color=missing_color, n_values=512)
    colors.nan_opacity = missing_opacity
    levels = np.linspace(*limits, colors.n_values)
    relative = levels / maximum
    if log_scale:
        # Warp the palette and keep the data and colorbar in Pa. log1p
        # preserves zero and symmetric colors for signed normal tractions.
        palette = np.sign(relative) * np.log1p(100 * np.abs(relative)) / np.log1p(100)
        if component == "normal":
            palette = (palette + 1) / 2
        colors.values = plt.get_cmap(colormap)(palette, bytes=True)
    # Keep the same fade near zero in both display modes.
    opacity = .06 + .94 * np.clip(np.abs(relative) / .12, 0, 1)
    colors.apply_opacity(np.rint(opacity * 255).astype(np.uint8))
    mesh_options = dict(scalars="traction", cmap=colors, clim=limits,
                        lighting=False, scalar_bar_args={"title": title, "fmt": "%.3g",
                                                         "width": .65, "position_x": .175,
                                                         "use_opacity": False},
                        name="surface_tractions", render=False)
    if nodes_m is not None:
        # FEM nodes visualize their projected triangle's value in Pa. Nodes
        # sharing a patch repeat its traction without adding force again.
        points = pv.PolyData(nodes_m[data["source_nodes"]] * 1e6)
        points.point_data["traction"] = values[data["source_faces"]]
        plotter.add_mesh(_surface_node_spheres(points), **mesh_options)
    else:
        surface = pv.PolyData.from_regular_faces(data["vertices_m"] * 1e6, data["faces"])
        surface.cell_data["traction"] = values
        plotter.add_mesh(surface, **mesh_options)


def showVectorField2(self, M, points_name, *, segmentation_mesh=None, segmentation_offset_um=None):
    display_image = getVectorFieldImage(self)

    try:
        field = getattr(M, points_name)
    except AttributeError:
        field = M.get_node_var(points_name)

    if len(self.result.stacks):
        stack_shape = np.array(self.result.stacks[0].shape[:3]) * np.array(self.result.stacks[0].voxel_size)
    else:
        stack_shape = None
    segmentation_mesh = M if segmentation_mesh is None else segmentation_mesh
    showVectorField(self.plotter, M, field, points_name,
                    scalebar_max=self.vtk_toolbar.getScaleMax(), show_nan=self.vtk_toolbar.use_nans.value(),
                    display_image=display_image, show_grid=self.vtk_toolbar.show_grid.value(),
                    factor=0.1*self.vtk_toolbar.arrow_scale.value(),
                    colormap=self.vtk_toolbar.colormap_chooser.value(),
                    colormap2=self.vtk_toolbar.colormap_chooser2.value(),
                    stack_shape=stack_shape,
                    segmentation_view=self.vtk_toolbar.segmentation_view(segmentation_mesh),
                    segmentation_mesh=segmentation_mesh, segmentation_offset_um=segmentation_offset_um,
                    segmentation_points_opacity=.85, **self.vtk_toolbar.segmentation_style())


def showVectorField(plotter: QtInteractor, obj: Solver, field: np.ndarray, name: str, center=None, center_color="m", show_nan=True, stack_shape=None,
                    show_all_points=False, factor=.1, scalebar_max=None, display_image=None, show_grid=True,
                    colormap="turbo", colormap2=None, stack_min_max=None, arrow_opacity=1, skip=1, log_scale=False,
                    show_surface=False, *, traction_component=None, traction_on_nodes=False,
                    segmentation_view=None, segmentation_mesh=None, segmentation_offset_um=None,
                    segmentation_color="lightgray", segmentation_opacity=.18, segmentation_points_opacity=1.):
    # ensure that the image is either with color channels or no channels
    if (display_image is not None) and (display_image[0].shape[2] == 1):
        display_image[0] = display_image[0][:, :, 0]

    # force rendering to be disabled while updating content to prevent flickering
    render = plotter.render
    plotter.render = lambda *args: None
    try:
        plotter.renderer.remove_bounds_axes()
        plotter.renderer.remove_bounding_box()

        scale = 1  # 1e-6

        if field is not None:
            obj_R = obj.nodes*1e6

            if skip != 1:
                N = int(np.sqrt(obj_R.shape[0]))
                x_unique = len(np.unique(obj_R[:, 0]))
                y_unique = len(np.unique(obj_R[:, 1]))
                z_unique = len(np.unique(obj_R[:, 2]))
                obj_R = obj_R.reshape(x_unique, y_unique, z_unique, 3)[::skip, ::skip, ::skip].reshape(-1, 3)
                field = field.reshape(x_unique, y_unique, z_unique, 3)[::skip, ::skip, ::skip].reshape(-1, 3)

            # get positions of nan values
            nan_values = np.any(np.isnan(field), axis=1)

            # create a point cloud
            point_cloud = pv.PolyData(obj_R)
            point_cloud.point_data[name] = field
            point_cloud.point_data[name + "_mag"] = np.linalg.norm(field, axis=1)
            # convert to common units
            if name == "displacements_measured" or name == "displacements_target" or name == "displacements":
                  # scale deformations to µN
                  point_cloud.point_data[name + "_mag2"] = 1e6*point_cloud.point_data[name + "_mag"].copy()
            if name == "forces":
                  # scale forces to pN
                  if log_scale:
                      # lgo10 can generate divide by zero errors here, but we are fine with receiving nan here
                      with np.errstate(divide='ignore', invalid='ignore'):
                          point_cloud.point_data[name + "_mag2"] = np.log10(1e12*point_cloud.point_data[name + "_mag"].copy())
                          point_cloud.point_data[name + "_mag2"] *= (point_cloud.point_data[name + "_mag2"] > point_cloud.point_data[name + "_mag2"]*0.1)
                  else:
                      point_cloud.point_data[name + "_mag2"] = 1e12 * point_cloud.point_data[name + "_mag"].copy()
            # hide nans
            point_cloud.point_data[name + "_mag2"][nan_values] = 0
            # show nans
            if not show_all_points and show_nan:
                R = obj_R[nan_values]
                if R.shape[0]:
                    point_cloud2 = pv.PolyData(R)
                    point_cloud2.point_data["nan"] = obj_R[nan_values, 0] * np.nan
            # NOTE: upstream used to hijack this NaN point cloud to display the
            # cell_boundary_mask -- which drew the surface nodes in the NaN colour
            # (grey) and hid the real NaNs. The surface nodes now get their own
            # actor in their own colour, see show_surface_nodes() below.
            R = obj_R[nan_values]

            # Keep NaN markers even when the valid vectors are all zero, but
            # skip their zero-length arrows and undefined automatic scaling.
            magnitudes = point_cloud[name + "_mag2"]
            arrows = None
            if np.any(np.isfinite(magnitudes) & (magnitudes > 0)):
                norm_stack_size = np.abs(np.max(obj_R) - np.min(obj_R))
                # The force color limit must not change glyph sizes.
                maximum = np.nanmax(magnitudes) if name == "forces" or scalebar_max is None else scalebar_max
                factor = factor * norm_stack_size / maximum
                arrows = point_cloud.glyph(orient=name, scale=name + "_mag2", factor=factor)

            title = name
            if name == "displacements_measured" or name == "displacements_target" or name == "displacements":
                title = "Deformations (µm)"
            elif name == "forces":
                title = "Forces (pN)"

            sargs = dict(#position_x=0.05, position_y=0.95,
                         title_font_size=15,
                         label_font_size=15,
                         n_labels=3,
                         title=title,
                         #italic=True,  ##height=0.25, #vertical=True,
                         fmt="%.1e",
                         color=plotter._theme.font.color,
                         font_family="arial")

            # show the points
            plotter.remove_actor("nans")
            if show_all_points:
                plotter.add_mesh(point_cloud, colormap=colormap, scalars=name + "_mag2", render=False)
            elif show_nan:
                if R.shape[0]:
                    plotter.add_mesh(point_cloud2, colormap=colormap, scalars="nan",
                                                         show_scalar_bar=False, render=False, name="nans")

            if arrows is not None:
                plotter.add_mesh(arrows, scalar_bar_args=sargs, colormap=colormap, name="arrows", opacity=arrow_opacity, render=False)
                plotter.auto_value = np.nanpercentile(magnitudes, 99.9)
                plotter.update_scalar_bar_range([0, plotter.auto_value if scalebar_max is None else scalebar_max])
            else:
                plotter.remove_actor("arrows")
                plotter.auto_value = 0.0
        else:
            plotter.remove_actor("arrows")
            plotter.remove_actor("nans")

        # plot center points if desired
        if center is not None:
            plotter.add_points(np.array([center])*1e6, color=center_color, point_size=10, render=False, name="center")
        else:
            plotter.remove_actor("center")

        if display_image is not None:
            img, voxel_size, z_pos = display_image  
            # adjust the direction of the underlying image 
            # the combination of following both operations does the job
            img_adjusted = img[:, ::-1]                             # mirror the image
            img_adjusted = np.swapaxes(img_adjusted, 1,0)   # switch axis
            if len(img_adjusted.shape) == 2 and colormap2 is not None and colormap2 != "gray":
                cmap = plt.get_cmap(colormap2)
                #print(img_adjusted.shape, img_adjusted.dtype, img_adjusted.min(), img_adjusted.mean(), img_adjusted.max())
                img_adjusted = (cmap(img_adjusted)*255).astype(np.uint8)[:,:, :3]
                #print(img_adjusted.shape, img_adjusted.dtype, img_adjusted.min(), img_adjusted.mean(), img_adjusted.max())
            # get coords
            xmin = (-img_adjusted.shape[1]/2)*voxel_size[0]*scale
            ymin = (-img_adjusted.shape[0]/2)*voxel_size[1]*scale
            x = np.linspace(xmin, -xmin, 10)
            y = np.linspace(ymin, -ymin, 10)
            x, y = np.meshgrid(x, y)
            z = z_pos*voxel_size[2]*scale+0*x
            # structureGrid
            curvsurf = pv.StructuredGrid(x, y, z)
            # Map the curved surface to a plane - use best fitting plane
            curvsurf.texture_map_to_plane(inplace=True)   
            tex = pv.numpy_to_texture(img_adjusted)
            # add image below arrow field            
            mesh = plotter.add_mesh(curvsurf, texture=tex, name="image_mesh")
        else:
            plotter.remove_actor("image_mesh")

        # surface-regularization nodes (drawn here so they share the deferred render)
        overlay_mesh = obj if segmentation_mesh is None else segmentation_mesh
        show_nodes = show_surface if segmentation_view is None else segmentation_view == "points"
        _draw_surface_nodes(plotter, overlay_mesh, show_nodes and traction_component is None,
                            show_preview_mesh=segmentation_view is None, offset_um=segmentation_offset_um,
                            opacity=segmentation_points_opacity)
        if segmentation_view == "surface" and traction_component is None:
            _draw_segmentation_surface(plotter, overlay_mesh, offset_um=segmentation_offset_um,
                                       color=segmentation_color, opacity=segmentation_opacity)
        if traction_component is not None or "surface_tractions" in plotter.actors:
            # Seg. off hides the neutral mask and keeps the colored interface.
            mask_opacity = 0. if segmentation_view == "off" else segmentation_opacity
            _draw_surface_tractions(plotter, getattr(obj, "surface_tractions", None), traction_component,
                                    nodes_m=obj.nodes if traction_component and traction_on_nodes else None,
                                    scalebar_max=scalebar_max, log_scale=log_scale, missing_color=segmentation_color,
                                    missing_opacity=mask_opacity)

        plotter.remove_bounds_axes()

        if show_grid == 2 and (field is not None or stack_min_max is not None):
            if field is not None:
                xmin, ymin, zmin = obj_R.min(axis=0)
                xmax, ymax, zmax = obj_R.max(axis=0)
            else:
                ((xmin, ymin, zmin), (xmax, ymax, zmax)) = stack_min_max
            corners = np.asarray([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmin, ymax, zmin], [xmax, ymax, zmin],
                                   [xmin, ymin, zmax], [xmax, ymin, zmax], [xmin, ymax, zmax], [xmax, ymax, zmax]])
            grid = pv.ExplicitStructuredGrid(np.asarray([2, 2, 2]), corners)
            plotter.add_mesh(grid, style='wireframe', render_lines_as_tubes=False, line_width=2, show_edges=True, name="border")
        elif show_grid == 3 and stack_shape is not None:
            xmin, xmax = -stack_shape[0]/2*scale, stack_shape[0]/2*scale
            ymin, ymax = -stack_shape[1]/2*scale, stack_shape[1]/2*scale
            zmin, zmax = -stack_shape[2]/2*scale, stack_shape[2]/2*scale
            corners = np.asarray([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmin, ymax, zmin], [xmax, ymax, zmin],
                                  [xmin, ymin, zmax], [xmax, ymin, zmax], [xmin, ymax, zmax], [xmax, ymax, zmax]])
            grid = pv.ExplicitStructuredGrid(np.asarray([2, 2, 2]), corners)
            plotter.add_mesh(grid, style='wireframe', render_lines_as_tubes=False, line_width=2,
                                            show_edges=True, name="border")
        else:
            plotter.remove_actor("border")
        if show_grid == 1 and (field is not None or stack_min_max is not None):
            if field is not None:
                xmin, ymin, zmin = obj_R.min(axis=0)
                xmax, ymax, zmax = obj_R.max(axis=0)
            else:
                ((xmin, ymin, zmin), (xmax, ymax, zmax)) = stack_min_max
            plotter.show_grid(bounds=[xmin, xmax, ymin, ymax, zmin, zmax], color=plotter.theme.font.color, render=False)
    finally:
        plotter.render = render
        plotter.render()
