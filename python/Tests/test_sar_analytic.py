# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#

"""Analytic and consistency tests for the SAR pipeline.

  - Local SAR = σ|E|²/(2ρ) verified against analytic formula
  - Two frequencies → both produce output
  - 1 g and 10 g SAR on Cartesian and cylindrical meshes: each cell against the cube calculated
    once more, hot spots against the exact mean over the cube
  - numThreads=1 vs numThreads=4 give bit-identical arrays (race-fix validation)
"""

import math
import os
import tempfile
import unittest
import numpy as np
import h5py

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.sar_calculation import SAR_Calculation
from openEMS.sar_utils import readSAR


def _make_raw_sar_hdf5(path, nx=4, ny=4, nz=4, cell_dx=1e-3,
                        conductivity=0.5, density=1000.0, e_field_x=1.0,
                        frequencies=None):
    """Write a raw SAR data HDF5 file matching the ProcessFieldsSAR format."""
    if frequencies is None:
        frequencies = [2.4e9]

    complex_dtype = np.dtype([('r', np.float32), ('i', np.float32)])

    cond_arr = np.empty((nx, ny, nz), dtype=np.float32); cond_arr[...] = conductivity
    dens_arr = np.empty((nx, ny, nz), dtype=np.float32); dens_arr[...] = density

    with h5py.File(path, 'w') as h5:
        h5.attrs['openEMS_HDF5_version'] = np.float64(0.3)

        for grp, n in (('Mesh', (nx, ny, nz)), ('CellWidth', (nx, ny, nz))):
            for axis, size in zip('xyz', n):
                h5['{}/{}'.format(grp, axis)] = ((np.arange(size) + 0.5) * cell_dx
                                       if grp == 'Mesh'
                                       else np.full(size, cell_dx)).astype(np.float64)

        h5['/CellData/Density']      = dens_arr
        h5['/CellData/Conductivity'] = cond_arr
        h5['/CellData/Volume']       = np.full((nx, ny, nz), cell_dx**3, dtype=np.float32)

        fd_grp = h5.require_group('/FieldData/FD')
        fd_grp.attrs['frequency'] = np.array(frequencies, dtype=np.float64)
        for n_idx in range(len(frequencies)):
            e_data = np.zeros((3, nx, ny, nz), dtype=complex_dtype)
            e_data[0, :, :, :]['r'] = e_field_x
            h5['/FieldData/FD/f{}'.format(n_idx)] = e_data


class _TempFiles:
    """Mixin: setUp creates self.in_path and self.out_path temp files."""
    _make_kw = {}

    def setUp(self):
        fd, self.in_path = tempfile.mkstemp(suffix='.h5')
        os.close(fd)
        fd, self.out_path = tempfile.mkstemp(suffix='.h5')
        os.close(fd)
        os.unlink(self.out_path)
        _make_raw_sar_hdf5(self.in_path, **self._make_kw)

    def tearDown(self):
        for p in (self.in_path, self.out_path):
            if os.path.exists(p):
                os.unlink(p)


class Test_LocalSAR_Analytic(_TempFiles, unittest.TestCase):
    """Local SAR = σ|E|²/(2ρ) on a 4×4×4 uniform phantom."""

    _make_kw = dict(nx=4, ny=4, nz=4, cell_dx=1e-3,
                    conductivity=0.5, density=1000.0, e_field_x=1.0)

    EXPECTED = 0.5 * 1.0**2 / (2.0 * 1000.0)  # 2.5e-4 W/kg

    def _calc(self):
        ok = SAR_Calculation(mass=0.0).CalcFromHDF5(self.in_path, self.out_path)
        self.assertTrue(ok)
        return readSAR(self.out_path)

    def test_sar_analytic_value(self):
        sar, _, _ = self._calc()
        np.testing.assert_allclose(sar, self.EXPECTED, rtol=1e-5)

    def test_all_cells_uniform(self):
        sar, _, _ = self._calc()
        self.assertEqual(float(sar.min()), float(sar.max()))

    def test_max_sar_attribute_correct(self):
        sar, _, data = self._calc()
        self.assertAlmostEqual(float(data['maxSAR']), self.EXPECTED, places=7)


class Test_TwoFrequencies(_TempFiles, unittest.TestCase):
    """Both frequencies produce an output dataset of the right shape."""

    _make_kw = dict(nx=4, ny=4, nz=4, cell_dx=1e-3,
                    conductivity=0.3, density=800.0, e_field_x=2.0,
                    frequencies=[1e9, 2e9])

    def setUp(self):
        super().setUp()
        SAR_Calculation(mass=0.0).CalcFromHDF5(self.in_path, self.out_path)

    def test_both_frequency_datasets_present(self):
        for f_idx in (0, 1):
            with self.subTest(f_idx=f_idx):
                sar, _, _ = readSAR(self.out_path, f_idx=f_idx)
                self.assertEqual(sar.shape, (4, 4, 4))


def _cube(center, width, cylinder, closed, cell_mass, mass, cell, kind=7):
    """The cube with this mass around a cell (kind 7) or from its lower or upper face in x, y or z
    on (kind 1 to 6): the share of each cell in it, and its lower and upper ends"""
    direction, upper = divmod(kind - 1, 2)
    size, ratio = 0.01, 0
    for _ in range(100):
        half = np.full(3, size)   # half of its edges
        middle = np.array([c[i] for c, i in zip(center, cell)])
        shares = []
        for n in range(3):
            if n==1 and cylinder:   # an arc at the radius of the middle, inside of the mesh
                half[1] = min(half[0]/max(min(middle[0], center[0][-1]), 1e-9), np.pi)
            if n==direction:
                middle[n] += (half[n] - width[n][cell[n]]/2)*(-1 if upper else 1)
            low, high = middle[n] - half[n], middle[n] + half[n]
            share = sum(np.clip(np.minimum(center[n] + width[n]/2, high + turn)
                                - np.maximum(center[n] - width[n]/2, low + turn), 0, None)
                        for turn in ((-2*np.pi, 0, 2*np.pi) if n==1 and closed else (0,)))/width[n]
            inside = 2*half[n]/width[n][cell[n]]
            if inside < 1:   # openEMS counts a cell that is wider than the cube in this way
                share = np.where(np.arange(len(share))==cell[n],
                                 abs(2*inside - 1) if n==direction else inside**2, 0)
            shares.append(share)
        share = np.einsum('i,j,k->ijk', *shares)
        last, ratio = ratio, (cell_mass*share).sum()/mass
        if abs(ratio - 1)<1e-6 or ratio==last<1:   # found, or not enough mass on this side
            break
        size /= ratio**(1/3)
    return share, middle - half, middle + half


class Test_AveragingCube(_TempFiles, unittest.TestCase):
    """The averaging cube on a Cartesian mesh and on a cylindrical one, where it is bent"""

    def _calc(self, calc, lines, sar, density, cylinder=True):
        """Average the local SAR: averaged SAR and kind of the cube of each cell"""
        center = [(n[1:] + n[:-1])/2 for n in lines]
        width = [np.diff(n) for n in lines]
        volume = np.einsum('i,j,k->ijk', *width)*(center[0][:, None, None] if cylinder else 1)
        _make_raw_sar_hdf5(self.in_path, *volume.shape, conductivity=1, density=density,
                           e_field_x=np.sqrt(2*density*sar))
        with h5py.File(self.in_path, 'r+') as h5:
            for name in ('Mesh', 'CellWidth', 'CellData/Volume'):
                del h5[name]
            for n, name in enumerate(('rho', 'alpha', 'z') if cylinder else 'xyz'):
                h5['Mesh/' + name] = center[n]
                h5['CellWidth/' + name] = width[n]
            h5['CellData/Volume'] = volume.astype(np.float32)
        self.assertTrue(calc.CalcFromHDF5(self.in_path, self.out_path, export_cube_stats=True))
        with h5py.File(self.out_path, 'r') as h5:
            result = [h5['FieldData/FD/f0' + n][()] for n in ('', '_CubeType')]
        os.unlink(self.out_path)
        return center, width, volume, result

    def _check_each_cell(self, seed, calc, size, start, cylinder, cells, scale=1):
        """A random mesh, SAR and density: the average of each cell is the one over its cube"""
        rng = np.random.RandomState(seed)
        lines = [np.append(0, np.cumsum(rng.uniform(1, 2, n))) for n in cells]
        lines = [n/n[-1]*length + first for n, length, first in zip(lines, size, start)]
        density = rng.uniform(500, 1500, cells)/scale**3
        density[:, :, (0, -1)] = 0
        density[-1] = 0
        if start[0]>0:   # in two of the alpha cells only an outer layer
            density[:-2, :2] = 0
        sar = rng.uniform(0, 1, cells)
        center, width, volume, (result, kind) = self._calc(calc, lines, sar, density, cylinder)
        lowest, highest = np.array([(n[0], n[-1]) for n in lines]).T   # where a cube has to end
        closed = cylinder and size[1]>6
        if closed:
            lowest[1], highest[1] = -np.inf, np.inf
            if start[0]==0:
                lowest[0] = -np.inf
        mesh = center, width, cylinder, closed, volume*density, 0.01
        covered = np.zeros(cells)   # largest average of the valid cubes that a cell is inside of
        for cell in map(tuple, np.argwhere(density>0)):
            share, low, high = _cube(*mesh, cell)
            valid = (low>=lowest).all() and (high<=highest).all()
            valid &= (volume*share)[density==0].sum() < 0.1*(volume*share).sum()
            for n in range(3):   # tissue in the outer layers of the cube
                layer = np.moveaxis(share*density, n, 0)[np.moveaxis(share, n, 0).any(axis=(1, 2))]
                valid &= layer[0].any() and layer[-1].any()
            self.assertEqual(kind[cell]==7, valid, cell)
            if kind[cell]==8:
                continue
            cubes = []   # average and volume of the cube, or of the six from a face on
            for k in (7,) if valid else range(1, 7):
                share = _cube(*mesh, cell, k)[0]
                mass = (volume*density*share).sum()
                if abs(mass/0.01 - 1) < 1e-5:
                    cubes.append(((sar*volume*density*share).sum()/mass, (volume*share).sum()))
            largest = 1.05*min(v for _, v in cubes)
            best = max(mean for mean, v in cubes if v<=largest)
            np.testing.assert_allclose(result[cell], best, rtol=1e-5, err_msg=str(cell))
            if valid:
                covered[share>1-1e-6] = np.maximum(covered[share>1-1e-6], best)
        np.testing.assert_allclose(result[kind==8], covered[kind==8], rtol=1e-5)

    def test_each_cell(self):
        calc = SAR_Calculation(mass=10, method='IEEE_62704')
        for seed, model in enumerate((
                ((.025, 2*np.pi, .04), (0, -3, 0), True, (6, 11, 5)),      # around the axis
                ((.035, 2*np.pi, .08), (.006, -3, 0), True, (7, 5, 6)),    # around a hole
                ((.035, .9, .08), (0, 0, 0), True, (7, 2, 6)),             # part of a circle
                ((8, 10, 8), (-4, -5, 0), False, (6, 3, 6), 200))):
            with self.subTest(seed=seed):
                self._check_each_cell(seed, calc, *model)

    def test_hot_spot(self):
        """A Gaussian beside the axis and on a Cartesian mesh: peak and auto range"""
        s, edge, x = 6e-3, 1e-2, .02
        exact = (np.sqrt(np.pi/2)*2*s/edge*math.erf(edge/s/np.sqrt(8)))**3
        calc = SAR_Calculation(mass=1, method='IEEE_62704', autoRange=3)
        r, y = np.arange(0, 41, 1.6)*1e-3, np.linspace(-.022, .022, 25)
        alpha = np.linspace(-np.pi, np.pi, 81)
        for cylinder in (True, False):
            lines = [r, alpha if cylinder else y, y]
            u, v, z = np.meshgrid(*((n[1:] + n[:-1])/2 for n in lines), indexing='ij')
            distance = u**2 + x**2 - 2*u*x*np.cos(v) if cylinder else (u - x)**2 + v**2
            sar = np.exp(-(distance + z**2)/2/s**2)
            density = 1000*((u<.038) & (abs(z)<.02) & (cylinder | (abs(v)<.02)))
            result = self._calc(calc, lines, sar, density, cylinder)[-1][0]
            with self.subTest(cylinder=cylinder):
                np.testing.assert_allclose(result.max(), exact, rtol=0.04)
                # the cells above -3 dB and half the edge of a cube around them, but all in alpha
                size = [min(i.max() + 1 + pad, n) - max(i.min() - pad, 0) for i, pad, n
                        in zip(np.nonzero(sar >= 10**-.3*sar.max()), (4, 3, 3), sar.shape)]
                self.assertEqual(result.shape, (size[0], 80 if cylinder else size[1], size[2]))

    def test_axis(self):
        """A cube goes on across the axis if the mesh starts there and is closed, up to rounding"""
        calc = SAR_Calculation(mass=1, method='IEEE_62704')
        circle = 2*np.pi - 1e-6
        for first, alpha, valid in ((0, np.nextafter(circle, 7), True), (0, circle, False),
                                    (.001, 2*np.pi, False)):
            lines = [(np.arange(13) + first)*2**-10, np.array([0, alpha]), np.arange(-9, 10, 2)*1e-3]
            density = np.full((12, 1, 9), 1000)
            density[-1] = density[:, :, 0] = density[:, :, -1] = 0
            kind = self._calc(calc, lines, np.ones((12, 1, 9)), density)[-1][1]
            with self.subTest(first=first, alpha=alpha):
                self.assertEqual(kind[0, 0, 4]==7, valid)

    def test_older_raw_data(self):
        """Raw data of older versions are refused: the alpha widths have the drawing unit in them"""
        message = ('SAR_Calculation::CalcFromHDF5: Error, the cell widths in alpha do not match the mesh: '
                   'the file is from an older openEMS version, please run the simulation again.')
        calc = SAR_Calculation(mass=1)
        width, limit = 1e6*2**-20, 2**-20   # the limit is 1e-6 of the width, without rounding
        lines = [np.arange(5)*1e-2, np.arange(3)*width, np.arange(5)*1e-2]
        self._calc(calc, lines, np.ones((4, 2, 4)), np.full((4, 2, 4), 1000))
        for new, valid in ((width - limit, True), (np.nextafter(width - limit, 0), False)):
            with h5py.File(self.in_path, 'r+') as h5:
                h5['CellWidth/alpha'][...] = new
            stderr = os.dup(2)
            with self.subTest(new=new), tempfile.TemporaryFile() as log:
                os.dup2(log.fileno(), 2)
                try:
                    self.assertEqual(calc.CalcFromHDF5(self.in_path, self.out_path), valid)
                finally:
                    os.dup2(stderr, 2)
                    os.close(stderr)
                log.seek(0)
                self.assertEqual(log.read().decode().splitlines(), [] if valid else [message])

    def test_simulation(self):
        """The 1 g dump is the average of the raw data, which have the cell widths in m and rad"""
        for cylinder in (True, False):
            fdtd = openEMS(CoordSystem=int(cylinder), NrTS=1000, EndCriteria=0)
            fdtd.SetGaussExcite(5e9, 4e9)
            fdtd.SetBoundaryCond(['PEC']*6)
            csx = ContinuousStructure(CoordSystem=int(cylinder))
            fdtd.SetCSX(csx)
            mesh = csx.GetGrid()
            mesh.SetDeltaUnit(1e-3)
            lines = [np.array([0, 2, 5, 9, 12, 14.5, 17, 20, 24])]*3
            if cylinder:
                lines[1] = np.linspace(-np.pi, np.pi, 8)
            for n in range(3):
                mesh.SetLines(n, lines[n])
            box = [n[0] for n in lines], [n[-1] for n in lines]
            csx.AddMaterial('tissue', kappa=1, density=1000).AddBox(*box)
            source = csx.AddExcitation('src', 0, [0, 0, 1])
            source.AddBox([12, lines[1][4], 5], [12, lines[1][4], 17])
            for name, dump_type in (('raw', 29), ('1g', 21)):
                csx.AddDump(name, dump_type=dump_type, dump_mode=2, file_type=1,
                            frequency=[5e9]).AddBox(*box)
            cwd = os.getcwd()   # Run() changes into the simulation path
            with self.subTest(cylinder=cylinder), tempfile.TemporaryDirectory() as path:
                try:
                    fdtd.Run(path, verbose=0)
                finally:
                    os.chdir(cwd)
                raw = os.path.join(path, 'raw.h5')
                self.assertTrue(SAR_Calculation(mass=1).CalcFromHDF5(raw, self.out_path))
                np.testing.assert_allclose(readSAR(os.path.join(path, '1g.h5'))[0],
                                           readSAR(self.out_path)[0], rtol=1e-5)
                with h5py.File(raw, 'r') as h5:
                    for n, name in enumerate(('rho', 'alpha', 'z') if cylinder else 'xyz'):
                        unit = 1 if name=='alpha' else 1e-3
                        width = np.diff(lines[n])*unit
                        np.testing.assert_allclose(h5['CellWidth/' + name][:len(width)], width)
                os.unlink(self.out_path)


class Test_ThreadConsistency(unittest.TestCase):
    """numThreads=1 and numThreads=4 produce bit-identical SAR arrays.

    Validates the race-condition fix in CalcAvgStep1SAR / CalcAvgStep2SAR.
    10×10×10 grid with 2 mm cells and 1 g averaging mass.
    """

    NX = NY = NZ = 10
    CELL_DX = 2e-3
    MASS_G  = 1.0

    def setUp(self):
        fd, self.in_path = tempfile.mkstemp(suffix='.h5')
        os.close(fd)
        fd, self.out1 = tempfile.mkstemp(suffix='.h5')
        os.close(fd)
        fd, self.out4 = tempfile.mkstemp(suffix='.h5')
        os.close(fd)
        os.unlink(self.out1)
        os.unlink(self.out4)

        rng = np.random.RandomState(seed=42)
        cond = rng.uniform(0.1, 1.0, (self.NX, self.NY, self.NZ)).astype(np.float32)
        _make_raw_sar_hdf5(self.in_path,
                           nx=self.NX, ny=self.NY, nz=self.NZ,
                           cell_dx=self.CELL_DX, conductivity=cond,
                           density=1000.0, e_field_x=1.0)

    def tearDown(self):
        for p in (self.in_path, self.out1, self.out4):
            if os.path.exists(p):
                os.unlink(p)

    def _run(self, out_path, num_threads):
        ok = SAR_Calculation(mass=self.MASS_G).CalcFromHDF5(
            self.in_path, out_path, numThreads=num_threads)
        self.assertTrue(ok)
        return readSAR(out_path)

    def test_single_vs_four_threads_identical(self):
        sar1, _, _ = self._run(self.out1, num_threads=1)
        sar4, _, _ = self._run(self.out4, num_threads=4)
        np.testing.assert_array_equal(sar1, sar4)

    def test_max_sar_matches_array_max(self):
        for out, n in ((self.out1, 1), (self.out4, 4)):
            with self.subTest(numThreads=n):
                sar, _, data = self._run(out, num_threads=n)
                self.assertAlmostEqual(float(data['maxSAR']), float(sar.max()), places=5)


if __name__ == '__main__':
    unittest.main()
