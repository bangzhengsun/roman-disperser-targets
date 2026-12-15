"""
Utilities for Roman Optical Model
"""

import warnings
import numpy as np

from numpy.polynomial.polynomial import polyval2d
from matplotlib.patches import Rectangle


class RomanDetectorCoordinates:
    """
    Helper class to handle all the coordinate transformations for WFI
    """

    def __init__(
        self,
        naxis1,
        naxis2,
        crpix1,
        crpix2,
        pos_angle_detector,
        pixel_scale,
        plate_scale,
        xy_centers,
        distortion=None,
    ):  # pylint: disable=too-many-positional-arguments
        ### Basic parameters
        self.naxis1 = naxis1
        self.naxis2 = naxis2
        self.crpix1 = crpix1
        self.crpix2 = crpix2
        self.pos_angle_detector = pos_angle_detector
        self.pixel_scale = pixel_scale
        self.plate_scale = plate_scale
        self.xy_centers = xy_centers
        self.distortion = distortion

        if not isinstance(self.xy_centers, dict):
            raise Exception("Provide xy_centers as a dict.")
        self.sca_list = np.array(list(self.xy_centers.keys()))

        ### Define the Polygons for each SCA
        self.sca_polygons = self.define_sca_polygons()

    def get_sca_center(self, sca):
        """
        Returns the center(s) for given SCAs
        """
        if np.ndim(sca) == 0:
            return self.xy_centers[sca][0], self.xy_centers[sca][1]
        xcen = np.array([self.xy_centers[s][0] for s in sca])
        ycen = np.array([self.xy_centers[s][1] for s in sca])
        return xcen, ycen

    def define_sca_polygons(
        self, lw=2, facecolor="none", edgecolor="k", alpha=0.9, zorder=10
    ):  # pylint: disable=too-many-positional-arguments
        """
        Defines the SCA locations on the MPA (in mm) and their sizes (in pix)
        """
        sca_polygons = {}
        for sca in self.sca_list:

            xy_cen = self.get_sca_center(sca=sca)
            xy_vrt = np.array(xy_cen) - (
                self.crpix1 / self.plate_scale,
                self.crpix2 / self.plate_scale,
            )
            dx = self.naxis1 / self.plate_scale
            dy = self.naxis2 / self.plate_scale

            sca_polygons[sca] = Rectangle(
                xy_vrt,
                dx,
                dy,
                angle=self.pos_angle_detector,
                rotation_point="center",
                lw=lw,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                zorder=zorder,
            )
        return sca_polygons

    def calculate_fpa_pos(
        self,
        ra,
        dec,
        pointing_ra,
        pointing_dec,
        pointing_pa,
        focal_pa=0,
    ):  # pylint: disable=too-many-positional-arguments
        """Project (ra, dec) onto a tangent plane at a reference pointing.

        Uses the gnomonic (tangent-plane) projection with an optional
        position-angle rotation and focal plane rotation.

        Parameters
        ----------
        ra, dec : array_like
            Right ascension and declination of the source(s) in degrees.
        pointing_ra, pointing_dec : float
            Reference point (field center) in degrees.
        pointing_pa : float, optional
            Position angle in degrees, measured East of North (default 0).
        focal_pa : float, optional
            Physical orientation of the focal plane coordinate system in
            degrees, measured East of North relative to the telescope
            (default 0). When using the Roman WFI's pa_aperture, this is
            set to 0 degrees.

        Returns
        -------
        x, y : ndarray
            Focal-plane coordinates in degrees.  With PA=0 and focal_pa=0,
            x points East and y points North.
        """
        # Convert everything to radians
        ra_rad = np.deg2rad(np.asarray(ra, dtype=float))
        dec_rad = np.deg2rad(np.asarray(dec, dtype=float))
        ra0 = np.deg2rad(pointing_ra)
        dec0 = np.deg2rad(pointing_dec)
        pa = np.deg2rad(-(pointing_pa + focal_pa))

        # ------------------------------------------------------------------
        # Step 1 + 2a: Shift RA so the reference point is at RA = 0,
        # then convert to 3D Cartesian coordinates on the unit sphere.
        # ------------------------------------------------------------------
        da = ra_rad - ra0  # relative RA
        cos_dec = np.cos(dec_rad)
        x = cos_dec * np.cos(da)
        y = cos_dec * np.sin(da)
        z = np.sin(dec_rad)

        # ------------------------------------------------------------------
        # Step 2b: Rotate about the y-axis by angle = dec0 - pi/2
        # to bring the reference point (which is now at dec=dec0, RA=0)
        # to the North Pole.
        #
        # The rotation angle is  theta_y = dec0 - pi/2, so:
        #   cos(theta_y) =  cos(dec0 - pi/2) =  sin(dec0)
        #   sin(theta_y) =  sin(dec0 - pi/2) = -cos(dec0)
        # ------------------------------------------------------------------
        sin_dec0 = np.sin(dec0)
        cos_dec0 = np.cos(dec0)

        # Apply R_y(dec0 - pi/2):
        #   x' =  cos(theta_y) * x + sin(theta_y) * z =  sin(dec0)*x - cos(dec0)*z
        #   y' =  y                                     (unchanged)
        #   z' = -sin(theta_y) * x + cos(theta_y) * z =  cos(dec0)*x + sin(dec0)*z
        xr = sin_dec0 * x - cos_dec0 * z
        yr = y
        zr = cos_dec0 * x + sin_dec0 * z

        # ------------------------------------------------------------------
        # Step 3: Gnomonic projection onto the tangent plane at the pole.
        # The y-axis rotation leaves yr pointing East, and xr points -Dec.
        # So to get xi=East, eta=North:
        #   xi  =  yr / zr   (East)
        #   eta = -xr / zr   (North)
        # ------------------------------------------------------------------
        xi = yr / zr
        eta = -xr / zr

        # ------------------------------------------------------------------
        # Step 4: Rotate by -(PA + focal_pa).
        # The FPA is oriented at (PA + focal_pa) on the sky. To transform
        # from sky to FPA, we apply the inverse: -(PA + focal_pa).
        # The matrix [cos, sin; -sin, cos] rotates N toward E for positive
        # angles.
        # ------------------------------------------------------------------
        cos_pa = np.cos(pa)
        sin_pa = np.sin(pa)
        x_out = cos_pa * xi + sin_pa * eta
        y_out = -sin_pa * xi + cos_pa * eta

        # Convert from radians to degrees
        return np.rad2deg(x_out), np.rad2deg(y_out)

    def match_pos_to_sca(self, xmpa, ympa):
        """
        Returns matching SCA in which the given point(s) lie
        Units are in 'mm'
        """
        xmpa, ympa = np.atleast_1d(xmpa), np.atleast_1d(ympa)
        pos = np.array([xmpa, ympa]).T
        cond = np.array(
            [
                self.sca_polygons[sca].contains_points(
                    self.sca_polygons[sca].get_data_transform().transform(pos)
                )
                for sca in self.sca_list
            ],
            dtype=bool,
        )
        j, i = np.where(cond)

        sca_match = np.zeros(len(xmpa), dtype=int)
        sca_match[i] = self.sca_list[j]

        xcens = np.array([self.xy_centers[sca][0] for sca in self.sca_list])
        for i in range(len(xmpa)):
            if sca_match[i] == 0:
                warnings.warn("No matching SCA; returning closest one.")
                xdist = np.abs(xmpa[i] - xcens)
                sca_column = self.sca_list[np.argsort(xdist)[:3]]
                ycens = np.array(
                    [self.xy_centers[sca][1] for sca in sca_column]
                )
                ydist = np.abs(ympa[i] - ycens)
                sca_match[i] = sca_column[np.argmin(ydist)]

        return sca_match if len(xmpa) > 1 else sca_match[0]

    def apply_chip_distortion(self, xsca, ysca, sca):
        """
        Returns the distorted SCA position [pixel] for a given reference position
        in the SCA [pixel]
        Input: xsca, ysca are pre-flight SCA position, in px, in detector plane (SCA)
        Output: xsca_dist, ysca_dist are the distorted in-flight SCA position, in px
        """
        if (
            (self.distortion is not None)
            and ("xdist_ij_coeff" in self.distortion[sca])
            and ("ydist_ij_coeff" in self.distortion[sca])
        ):
            ### Use the 2D polynomial distortion coefficients, if available
            xsca_dist = (
                polyval2d(
                    (xsca - self.crpix1) / self.naxis1,
                    (ysca - self.crpix2) / self.naxis2,
                    self.distortion[sca]["xdist_ij_coeff"],
                )
                * self.naxis1
                + self.crpix1
            )
            ysca_dist = (
                polyval2d(
                    (xsca - self.crpix1) / self.naxis1,
                    (ysca - self.crpix2) / self.naxis2,
                    self.distortion[sca]["ydist_ij_coeff"],
                )
                * self.naxis2
                + self.crpix2
            )
        elif (
            (self.distortion is not None)
            and ("Aff_coeff" in self.distortion[sca])
            and ("dpx_coeff" in self.distortion[sca])
        ):
            ### Use the Affine distortion coefficients, if available
            xsca_dist, ysca_dist = chip_affine(
                xsca,
                ysca,
                aff=np.array(self.distortion[sca]["Aff_coeff"]),
                d_px=np.array(self.distortion[sca]["dpx_coeff"]),
                crpix=self.crpix1,
            )
        else:
            warnings.warn(
                f"No distortion coefficients found for SCA {sca}. Returning input positions."
            )
            xsca_dist, ysca_dist = xsca, ysca

        return xsca_dist, ysca_dist

    def remove_chip_distortion(self, xsca, ysca, sca):
        """
        Returns the undistorted SCA position [pixel] for a given distorted position
        in the SCA [pixel]
        Input: xsca, ysca are distorted SCA position, in px, in detector plane (SCA)
        Output: xsca_undist, ysca_undist are the undistorted pre-flight SCA position, in px
        """
        if (
            (self.distortion is not None)
            and ("xdist_inv_ij_coeff" in self.distortion[sca])
            and ("ydist_inv_ij_coeff" in self.distortion[sca])
        ):
            ### Use the 2D polynomial distortion coefficients, if available
            xsca_undist = (
                polyval2d(
                    (xsca - self.crpix1) / self.naxis1,
                    (ysca - self.crpix2) / self.naxis2,
                    self.distortion[sca]["xdist_inv_ij_coeff"],
                )
                * self.naxis1
                + self.crpix1
            )
            ysca_undist = (
                polyval2d(
                    (xsca - self.crpix1) / self.naxis1,
                    (ysca - self.crpix2) / self.naxis2,
                    self.distortion[sca]["ydist_inv_ij_coeff"],
                )
                * self.naxis2
                + self.crpix2
            )
        elif (
            (self.distortion is not None)
            and ("Aff_coeff" in self.distortion[sca])
            and ("dpx_coeff" in self.distortion[sca])
        ):
            ### Use the Affine distortion coefficients, if available
            xsca_undist, ysca_undist = chip_affine_inverse(
                xsca,
                ysca,
                aff=np.array(self.distortion[sca]["Aff_coeff"]),
                d_px=np.array(self.distortion[sca]["dpx_coeff"]),
                crpix=self.crpix1,
            )
        else:
            warnings.warn(
                f"No distortion coefficients found for SCA {sca}. Returning input positions."
            )
            xsca_undist, ysca_undist = xsca, ysca

        return xsca_undist, ysca_undist

    def convert_sca_to_mpa(self, xsca, ysca, sca, distortion=True):
        """
        Returns MPA position [mm] for reference position in the SCA [pixel]
        Input: xsca, ysca are source position, in px, in detector plane (SCA)
        Output: xmpa, ympa are source position, in mm, in focal plane (MPA)
        """
        if distortion:
            xsca, ysca = self.remove_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        dx = (xsca - self.crpix1) * -1
        dy = ysca - self.crpix2

        xoff = dx / self.plate_scale
        yoff = dy / self.plate_scale

        xcen, ycen = self.get_sca_center(sca=sca)
        xmpa = xoff + xcen
        ympa = yoff + ycen

        return xmpa, ympa

    def convert_mpa_to_sca(self, xmpa, ympa, sca, distortion=True):
        """
        Returns SCA position [pixel] for reference position in the MPA [mm]
        Input: xmpa, ympa are source position, in px, in detector plane (SCA)
        Output: xfpa, yfpa are source position, in deg, in focal plane (FPA)
        """
        xcen, ycen = self.get_sca_center(sca=sca)
        xoff = xmpa - xcen
        yoff = ympa - ycen

        xrot = xoff * self.plate_scale
        yrot = yoff * self.plate_scale

        xsca = -xrot + self.crpix1
        ysca = yrot + self.crpix2

        if distortion:
            xsca, ysca = self.apply_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        return xsca, ysca

    def convert_sca_to_fpa(self, xsca, ysca, sca, distortion=True):
        """
        Returns FPA position [degree] for reference position in the SCA [px]
        Input: xsca, ysca are source position, in px, in detector plane (SCA)
        Output: xfpa, yfpa are source position, in deg, in focal plane (FPA)
        """
        if distortion:
            xsca, ysca = self.remove_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        dx = (xsca - self.crpix1) * -1
        dy = ysca - self.crpix2

        xcen, ycen = self.get_sca_center(sca=sca)
        xfpa = (xcen * self.plate_scale + dx) * self.pixel_scale / 3600
        yfpa = (ycen * self.plate_scale + dy) * self.pixel_scale / 3600

        return xfpa, yfpa

    def convert_fpa_to_sca(self, xfpa, yfpa, sca, distortion=True):
        """
        Returns SCA position [pixel] for reference position in the FPA [degree]
        Input: xfpa, yfpa are source position, in deg, in focal plane (FPA)
        Output: xsca, ysca are source position, in px, in detector plane (SCA)
        """
        xcen, ycen = self.get_sca_center(sca=sca)
        dx = (xfpa * 3600 / self.pixel_scale) - (xcen * self.plate_scale)
        dy = (yfpa * 3600 / self.pixel_scale) - (ycen * self.plate_scale)

        xsca = -dx + self.crpix1
        ysca = dy + self.crpix2

        if distortion:
            xsca, ysca = self.apply_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        return xsca, ysca

    def convert_fpa_to_mpa(self, xfpa, yfpa):

        xmpa = xfpa * 3600 / self.pixel_scale / self.plate_scale
        ympa = yfpa * 3600 / self.pixel_scale / self.plate_scale

        return xmpa, ympa

    def convert_mpa_to_fpa(self, xmpa, ympa):

        xfpa = xmpa * self.plate_scale * self.pixel_scale / 3600
        yfpa = ympa * self.plate_scale * self.pixel_scale / 3600

        return xfpa, yfpa

    def generate_xyfpa_grid(self, npts, custom_slice=None):
        """
        Utility function to generate a grid of (x,y) in FPA coords
        """
        xref_fpa, yref_fpa, ref_sca = [], [], []
        for sca in self.sca_list:

            xref, yref = np.mgrid[
                0 : self.naxis1 : npts * 1j,
                0 : self.naxis2 : npts * 1j,
            ]

            if custom_slice is not None:
                xref = xref[custom_slice, custom_slice]
                yref = yref[custom_slice, custom_slice]

            xyref_fpa = self.convert_sca_to_fpa(
                xsca=xref.ravel(),
                ysca=yref.ravel(),
                sca=sca,
            )
            xref_fpa = np.concatenate([xref_fpa, xyref_fpa[0]])
            yref_fpa = np.concatenate([yref_fpa, xyref_fpa[1]])
            ref_sca = np.concatenate([ref_sca, [sca] * len(xyref_fpa[0])])

        return xref_fpa, yref_fpa, ref_sca


def transform_wl(wl, wl_reference, kind, inverse=False):
    """
    Helper function to transform the wllengths for use in the optical model
    """
    if kind == "linear":
        if not inverse:
            return wl - wl_reference
        else:
            return wl + wl_reference
    elif kind == "log":
        if not inverse:
            return np.log10(wl / wl_reference)
        else:
            return 10**wl * wl_reference
    else:
        raise Exception("Invalid kind provided: choose from 'linear' or 'log'.")


def chip_affine(x, y, aff, d_px, crpix):
    """
    Affine transformation
    """
    u, v = x - crpix, y - crpix
    return (
        crpix + aff[0, 0] * u + aff[0, 1] * v + d_px[0],
        crpix + aff[1, 0] * u + aff[1, 1] * v + d_px[1],
    )


def chip_affine_inverse(x, y, aff, d_px, crpix):
    """
    Inverse affine transformation
    """
    u, v = x - crpix - d_px[0], y - crpix - d_px[1]
    det = aff[0, 0] * aff[1, 1] - aff[0, 1] * aff[1, 0]
    return (
        crpix + (aff[1, 1] * u - aff[0, 1] * v) / det,
        crpix + (-aff[1, 0] * u + aff[0, 0] * v) / det,
    )
