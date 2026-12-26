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

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from CSXCAD import ContinuousStructure
from CSXCAD.CSProperties import ABCtype
from openEMS.openEMS import openEMS
from openEMS.physical_constants import C0


def _make_csx_with_grid():
    csx = ContinuousStructure()
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    grid.SetLines('x', np.linspace(-50, 50, 11))
    grid.SetLines('y', np.linspace(-50, 50, 11))
    grid.SetLines('z', np.linspace(-5, 5, 5))
    return csx


class Test_Constructor(unittest.TestCase):
    def test_default(self):
        fdtd = openEMS()
        self.assertIsNotNone(fdtd)

    def test_nrts(self):
        fdtd = openEMS(NrTS=1e4)
        self.assertIsNotNone(fdtd)

    def test_end_criteria(self):
        fdtd = openEMS(EndCriteria=1e-6)
        self.assertIsNotNone(fdtd)

    def test_max_time(self):
        fdtd = openEMS(MaxTime=1e-9)
        self.assertIsNotNone(fdtd)

    def test_oversampling(self):
        fdtd = openEMS(OverSampling=10)
        self.assertIsNotNone(fdtd)

    def test_coord_system_cartesian(self):
        fdtd = openEMS(CoordSystem=0)
        self.assertIsNotNone(fdtd)

    def test_coord_system_cylindrical(self):
        fdtd = openEMS(CoordSystem=1)
        self.assertIsNotNone(fdtd)

    def test_timestep_factor(self):
        fdtd = openEMS(TimeStepFactor=0.9)
        self.assertIsNotNone(fdtd)

    def test_timestep_method(self):
        fdtd = openEMS(TimeStepMethod=1)
        self.assertIsNotNone(fdtd)

    def test_cell_constant_material(self):
        fdtd = openEMS(CellConstantMaterial=1)
        self.assertIsNotNone(fdtd)

    def test_seamless_metal(self):
        fdtd = openEMS(SeamlessMetal=True)
        self.assertIsNotNone(fdtd)

    def test_multigrid(self):
        fdtd = openEMS(MultiGrid=[10.0])
        self.assertIsNotNone(fdtd)

    def test_unknown_kwarg_raises(self):
        with self.assertRaises(AssertionError):
            openEMS(UnknownOption=42)

    def test_multiple_kwargs(self):
        fdtd = openEMS(NrTS=5e4, EndCriteria=1e-5, TimeStepFactor=0.95)
        self.assertIsNotNone(fdtd)


class Test_CoordSystem(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()

    def test_cartesian(self):
        self.fdtd.SetCoordSystem(0)

    def test_cylindrical(self):
        self.fdtd.SetCoordSystem(1)

    def test_invalid_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.SetCoordSystem(2)

    def test_negative_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.SetCoordSystem(-1)


class Test_MultiGrid(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()

    def test_valid(self):
        self.fdtd.SetMultiGrid([10.0, 20.0])

    def test_empty_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.SetMultiGrid([])


class Test_BoundaryConditions(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()

    def test_int_all_pec(self):
        self.fdtd.SetBoundaryCond([0, 0, 0, 0, 0, 0])

    def test_int_mixed(self):
        self.fdtd.SetBoundaryCond([0, 1, 2, 3, np.int64(0), np.int32(1)])

    def test_string_pec(self):
        self.fdtd.SetBoundaryCond(['PEC', 'PEC', 'PEC', 'PEC', 'PEC', 'PEC'])

    def test_string_pmc(self):
        self.fdtd.SetBoundaryCond(['PMC', 'PMC', 'PMC', 'PMC', 'PMC', 'PMC'])

    def test_string_mur(self):
        self.fdtd.SetBoundaryCond(['MUR', 'MUR', 'MUR', 'MUR', 'MUR', 'MUR'])

    def test_string_pml(self):
        self.fdtd.SetBoundaryCond(['PML_8', 'PML_8', 'PML_8', 'PML_8', 'PML_8', 'PML_8'])

    def test_pml_custom_size(self):
        self.fdtd.SetBoundaryCond(['PML_16', 'PML_16', 'PML_8', 'PML_8', 'PEC', 'PEC'])

    def test_mixed_int_string(self):
        self.fdtd.SetBoundaryCond([0, 'PMC', 'MUR', 'PML_8', 'PEC', 1])

    def test_wrong_length_short_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.SetBoundaryCond([0, 0, 0, 0, 0])

    def test_wrong_length_long_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.SetBoundaryCond([0, 0, 0, 0, 0, 0, 0])

    def test_invalid_raises(self):
        for bc in ('UNKNOWN', 'PML', 'PML_x', 'PML_-8', 'mur', -1, 4, 2.0, None):
            with self.subTest(bc=bc), self.assertRaisesRegex(ValueError, "ymin.*'PML_8'"):
                self.fdtd.SetBoundaryCond(['PEC', 'PEC', bc, 'PEC', 'PEC', 'PEC'])


class Test_LibraryArguments(unittest.TestCase):
    def test_false_option_does_not_hide_the_following_ones(self):
        # an option that is switched off must not end the option list: what
        # follows it, here an invalid option, still has to be looked at
        with self.assertRaisesRegex(RuntimeError, 'not-an-option'):
            openEMS()._SetLibraryArguments({'debug_PEC': False, 'not_an_option': True})

    def test_no_abbreviated_option(self):
        # the documented names are complete, and a part of one is a typo, not the option
        names = re.findall(r'^ *\* (\w+) \(', openEMS.Run.__doc__, re.M)
        self.assertIn('verbose', names)
        for name in names:
            openEMS()._SetLibraryArguments({name: {'engine': 'fastest', 'verbose': 0}.get(name, 1)})
        with self.assertRaisesRegex(RuntimeError, 'verbos'):
            openEMS()._SetLibraryArguments({'verbos': 1})

    def test_unknown_engine(self):
        # a typo must not silently run the default engine
        with self.assertRaisesRegex(RuntimeError, "'cuda'.*engine"):
            openEMS()._SetLibraryArguments({'engine': 'cuda'})


class Test_Excitation(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()

    def test_gauss(self):
        self.fdtd.SetGaussExcite(f0=1e9, fc=500e6)

    def test_gauss_zero_center(self):
        self.fdtd.SetGaussExcite(f0=0, fc=10e9)

    def test_sinus(self):
        self.fdtd.SetSinusExcite(2.4e9)

    def test_dirac(self):
        self.fdtd.SetDiracExcite(10e9)

    def test_step(self):
        self.fdtd.SetStepExcite(10e9)

    def test_custom(self):
        self.fdtd.SetCustomExcite('sin(2*pi*1e9*t)', f0=1e9, fmax=2e9)


class Test_SetCSX(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()
        self.csx  = ContinuousStructure()

    def test_set_and_get(self):
        self.fdtd.SetCSX(self.csx)
        self.assertIs(self.fdtd.GetCSX(), self.csx)

    def test_get_without_set_returns_none(self):
        self.assertIsNone(self.fdtd.GetCSX())

    def test_lumped_port_without_csx_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.AddLumpedPort(1, 50, [0, 0, -1], [0, 0, 1], 'z', excite=1)

    def test_rect_wg_port_without_csx_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.AddRectWaveGuidePort(1, [0, 0, 0], [0, 0, 10], 'z', 20e-3, 10e-3, 'TE10', excite=0)

    def test_msl_port_without_csx_raises(self):
        with self.assertRaises(Exception):
            metal = ContinuousStructure().AddMetal('metal')
            self.fdtd.AddMSLPort(1, metal, [0, 0, 0], [100, 0, 10], 'x', 'z', excite=0)

    def test_nf2ff_without_csx_raises(self):
        with self.assertRaises(Exception):
            self.fdtd.CreateNF2FFBox()


class Test_AbsorbingSheet(unittest.TestCase):
    """A local absorbing sheet reads the fields in front of it: these lines must exist, else it is skipped."""

    def _is_used(self, line, positive, abc_type):
        """ Does openEMS use a sheet on this z line of a mesh with the z lines 0 to 5? If not, it has to say so. """
        fdtd = openEMS(NrTS=100)
        fdtd.SetGaussExcite(10e6, 9e6)
        fdtd.SetBoundaryCond(['PEC']*6)
        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        for n in range(3):
            csx.GetGrid().SetLines(n, np.arange([7, 8, 6][n]))
        csx.AddExcitation('src', exc_type=0, exc_val=[1, 0, 0]).AddBox([1, 1, 3], [4, 4, 3])
        sheet = csx.AddAbsorbingBC('sheet', NormalSignPositive=positive, AbsorbingBoundaryType=abc_type,
                                   PhaseVelocity=C0).AddBox([0, 0, line], [5, 5, line])
        cwd, stderr = os.getcwd(), os.dup(2)   # Run() changes into the simulation path
        with tempfile.TemporaryDirectory() as path, tempfile.TemporaryFile() as log:
            os.dup2(log.fileno(), 2)
            try:
                self.assertEqual(fdtd.Run(path, setup_only=True, verbose=0), 0)
            finally:
                os.dup2(stderr, 2)
                os.close(stderr)
                os.chdir(cwd)
            log.seek(0)
            self.assertEqual(b'faces the outside' in log.read(), not sheet.GetPrimitiveUsed())
        return sheet.GetPrimitiveUsed()

    def test_sheet_at_the_edge(self):
        mur, super_abs = ABCtype.MUR_1ST, ABCtype.MUR_1ST_SA
        for positive, abc_type, lines in ((False, mur, [1, 2, 3, 4, 5]), (False, super_abs, [2, 3, 4, 5]),
                                          (True, mur, [0, 1, 2, 3, 4]), (True, super_abs, [0, 1, 2, 3, 4])):
            used = [line for line in range(6) if self._is_used(line, positive, abc_type)]
            self.assertEqual(used, lines, f'normal positive: {positive}, type: {abc_type}')


class Test_CreateNF2FFBox(unittest.TestCase):
    """The recording directions are derived from the boundary conditions, but
    must be overridable: an antenna whose feed crosses one face needs that
    face left out of the Huygens surface (see Tutorials/Conical_Horn_Antenna).
    """

    def setUp(self):
        self.fdtd = openEMS()
        self.fdtd.SetCSX(_make_csx_with_grid())
        self.start = [-40, -40, -4]
        self.stop  = [ 40,  40,  4]

    def test_explicit_directions_override_the_derived_ones(self):
        self.fdtd.SetBoundaryCond(['PML_8']*6)
        nf2ff = self.fdtd.CreateNF2FFBox('nf2ff', self.start, self.stop,
                                         directions=[1, 1, 1, 1, 0, 1])
        self.assertEqual(list(nf2ff.directions), [1, 1, 1, 1, 0, 1])

    def test_directions_still_derived_from_boundary_conditions(self):
        # a PEC boundary disables its direction and mirrors instead
        self.fdtd.SetBoundaryCond(['PML_8', 'PML_8', 'PML_8', 'PML_8', 'PEC', 'PML_8'])
        nf2ff = self.fdtd.CreateNF2FFBox('nf2ff', self.start, self.stop)
        self.assertEqual(list(nf2ff.directions), [True]*4 + [False, True])
        self.assertEqual(list(nf2ff.mirror), [0, 0, 0, 0, 1, 0])


class Test_LumpedRLC(unittest.TestCase):
    """A lumped element with an L has no PML version: one that touches the PML is skipped."""

    def _is_skipped(self, fdtd):
        """ Set openEMS up without a run: does it say that it skips the element 'rlc'? """
        cwd, stderr = os.getcwd(), os.dup(2)   # Run() changes into the simulation path
        with tempfile.TemporaryDirectory() as path, tempfile.TemporaryFile() as log:
            os.dup2(log.fileno(), 2)
            try:
                self.assertEqual(fdtd.Run(path, setup_only=True, verbose=0), 0)
            finally:
                os.dup2(stderr, 2)
                os.close(stderr)
                os.chdir(cwd)
            log.seek(0)
            return re.search(rb'touches the PML.* ID: \d+ @ Property: rlc', log.read()) is not None

    def _is_used(self, n, line, bc):
        """ Does openEMS use an element along x that starts at this line of axis n, 2 cells long and 1 cell wide?
            If not, it has to say so. bc: the lower and upper boundary """
        fdtd = openEMS(NrTS=100)
        fdtd.SetGaussExcite(1e9, 1e9)
        fdtd.SetBoundaryCond(bc*3)
        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        csx.GetGrid().SetDeltaUnit(1e-3)
        for a in range(3):
            csx.GetGrid().SetLines(a, np.arange(17))
        csx.AddExcitation('src', exc_type=0, exc_val=[0, 0, 1]).AddBox([8, 8, 8], [8, 8, 9])
        start = np.array([8, 7, 7])
        start[n] = line
        element = csx.AddLumpedElement('rlc', ny='x', R=50, L=1e-9).AddBox(start, start + [2, 1, 1])
        self.assertEqual(self._is_skipped(fdtd), not element.GetPrimitiveUsed())
        return element.GetPrimitiveUsed()

    def test_element_at_the_pml(self):
        # PML_4: the lines 0 to 4 or 12 to 16; two PML_8 do not fit into the mesh and are dropped
        for bc, lines in ((['PML_4', 'MUR'], range(5, 15)), (['PEC', 'PML_4'], range(0, 11)),
                          (['PML_8', 'PML_8'], range(0, 15))):
            for n in range(3):
                used = [line for line in range(15) if self._is_used(n, line, bc)]
                self.assertEqual(used, list(lines), f'axis {n}, {bc}')

    def test_element_at_the_pml_of_the_inner_grid(self):
        # a cylindrical multi-grid: its inner grid, here up to r=10, has PML extensions of its own
        for line, skipped in ((4, True), (5, False), (11, False), (12, True)):
            fdtd = openEMS(NrTS=100, CoordSystem=1, MultiGrid=[10])
            fdtd.SetGaussExcite(1e9, 1e9)
            fdtd.SetBoundaryCond(['PEC', 'MUR', 'PEC', 'PEC', 'PML_4', 'PML_4'])
            csx = ContinuousStructure(CoordSystem=1)
            fdtd.SetCSX(csx)
            csx.GetGrid().SetDeltaUnit(1e-3)
            csx.GetGrid().SetLines('r', np.arange(4, 21))
            csx.GetGrid().SetLines('a', np.linspace(-np.pi, np.pi, 33))
            csx.GetGrid().SetLines('z', np.arange(17))
            csx.AddExcitation('src', exc_type=0, exc_val=[0, 0, 1]).AddBox([7, 0, 8], [7, 0, 9])
            csx.AddLumpedElement('rlc', ny='z', R=50, L=1e-9).AddBox([6, 0, line], [6, 0, line+1])
            self.assertEqual(self._is_skipped(fdtd), skipped, f'z line {line}')


class Test_AddLumpedPort(unittest.TestCase):
    def setUp(self):
        self.fdtd = openEMS()
        self.csx  = _make_csx_with_grid()
        self.fdtd.SetCSX(self.csx)

    def test_passive_port(self):
        port = self.fdtd.AddLumpedPort(1, 50, [0, 0, -1], [0, 0, 1], 'z', excite=0)
        self.assertIsNotNone(port)

    def test_active_port(self):
        port = self.fdtd.AddLumpedPort(1, 50, [0, 0, -1], [0, 0, 1], 'z', excite=1)
        self.assertIsNotNone(port)

    def test_short_port_r_zero(self):
        port = self.fdtd.AddLumpedPort(2, 0, [-5, 0, -1], [-5, 0, 1], 'z', excite=0)
        self.assertIsNotNone(port)

    def test_edges2grid(self):
        n_lines_before = self.csx.GetGrid().GetQtyLines('z')
        self.fdtd.AddLumpedPort(1, 50, [0, 0, -2], [0, 0, 2], 'z', excite=0, edges2grid='z')
        n_lines_after = self.csx.GetGrid().GetQtyLines('z')
        self.assertGreaterEqual(n_lines_after, n_lines_before)


class Test_Run(unittest.TestCase):
    # Run() changes into sim_path, so every test starts and ends in a known directory
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        self.fdtd = openEMS(NrTS=10)
        self.fdtd.SetGaussExcite(1e9, 1e9)
        self.fdtd.SetBoundaryCond(['PEC'] * 6)
        self.fdtd.SetCSX(_make_csx_with_grid())

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def assertInDir(self, path):
        self.assertEqual(Path(os.getcwd()).resolve(), Path(path).resolve())

    def test_relative_sim_path(self):
        self.fdtd.Run('sim', setup_only=True, verbose=0)
        self.assertInDir(os.path.join(self.tmp.name, 'sim'))

    def test_sim_path_through_symlink(self):
        os.mkdir('real')
        try:
            os.symlink('real', 'link')
        except OSError:  # Windows without developer mode
            self.skipTest('cannot create symlinks')
        self.fdtd.Run(os.path.join(self.tmp.name, 'link'), setup_only=True, verbose=0)
        self.assertInDir(os.path.join(self.tmp.name, 'real'))

    def test_memory_check(self):
        # too little free memory for the fields of the mesh stops the setup before the build, unless told not to check
        os.environ['OPENEMS_AVAILABLE_MEMORY'] = '1000'   # bytes; the 605 nodes need at least 24 each
        try:
            with self.assertRaisesRegex(RuntimeError, 'GiB of memory'):
                self.fdtd.Run(os.path.join(self.tmp.name, 'a'), setup_only=True, verbose=0)
            fdtd = openEMS(NrTS=10)
            fdtd.SetGaussExcite(1e9, 1e9)
            fdtd.SetBoundaryCond(['PEC'] * 6)
            fdtd.SetCSX(_make_csx_with_grid())
            self.assertEqual(fdtd.Run(os.path.join(self.tmp.name, 'b'), setup_only=True, verbose=0, no_memory_check=True), 0)
        finally:
            os.environ.pop('OPENEMS_AVAILABLE_MEMORY', None)

    def test_failed_setup_raises(self):
        # with the reason, and not as a return value a script does not look at
        def run(excite=True, csx=None, NrTS=10, **kw):
            fdtd = openEMS(NrTS=NrTS, **kw)
            if excite:
                fdtd.SetGaussExcite(1e9, 1e9)
            if csx is not None:
                fdtd.SetCSX(csx)
            fdtd.Run('sim', verbose=0)
        flat = _make_csx_with_grid()
        flat.GetGrid().SetLines('y', [0, 1])
        coarse = _make_csx_with_grid()
        coarse.GetGrid().SetDeltaUnit(1)    # cells of meters at 1 GHz
        negative = ContinuousStructure(CoordSystem=1)
        for d in 'raz':
            negative.GetGrid().SetLines(d, [-1, 0, 1, 2])
        for reason, kw in (('geometry',               dict()),
                           ('excitation',             dict(csx=_make_csx_with_grid(), excite=False)),
                           ('timestep.*too large',    dict(csx=coarse)),
                           ('number of timesteps',    dict(csx=_make_csx_with_grid(), NrTS=0)),
                           ('3 mesh lines.*y',        dict(csx=flat)),
                           ('radius.*negative',       dict(csx=negative, CoordSystem=1))):
            with self.subTest(reason), self.assertRaisesRegex(RuntimeError, reason):
                run(**kw)
        self.assertEqual(self.fdtd.Run(self.tmp.name, no_simulation=True, verbose=0), 0)

    def test_multi_grid_keeps_the_mesh(self):
        # the setup of the inner grid cuts the mesh of the user, who gets it back, also after a failure
        csx = ContinuousStructure(CoordSystem=1)
        lines = (np.linspace(0, 20, 21), np.linspace(0, 2*np.pi, 17), np.linspace(-10, 10, 5))
        for n in range(3):
            csx.GetGrid().SetLines(n, lines[n])
        csx.GetGrid().SetDeltaUnit(1e-3)
        fdtd = openEMS(NrTS=10, CoordSystem=1, MultiGrid=[1, 10])   # too few lines inside of 1
        fdtd.SetGaussExcite(1e9, 1e9)
        fdtd.SetCSX(csx)
        with self.assertRaisesRegex(RuntimeError, 'multi grid'):
            fdtd.Run(self.tmp.name, setup_only=True, verbose=0)
        fdtd.SetMultiGrid([10])
        fdtd.Run(self.tmp.name, setup_only=True, verbose=0)
        for n in range(3):
            np.testing.assert_array_equal(csx.GetGrid().GetLines(n), lines[n])

    def test_max_time(self):
        # a time, so another number of timesteps on every mesh, and at most NrTS
        fdtd = openEMS(NrTS=100, EndCriteria=0, MaxTime=200e-12)
        fdtd.SetGaussExcite(1e9, 1e9)
        fdtd.SetCSX(_make_csx_with_grid())
        def run():
            fdtd.Run(self.tmp.name, dump_statistics=True, verbose=0)
            _, dt, steps = np.loadtxt('openEMS_stats.txt', comments='%')[:3]
            return dt, steps
        dt_coarse, steps = run()
        self.assertEqual(steps, int(200e-12/dt_coarse))
        fdtd.GetCSX().GetGrid().SetLines('z', np.linspace(-5, 5, 9))
        dt, steps = run()
        self.assertLess(dt, 0.7*dt_coarse)
        self.assertEqual(steps, int(200e-12/dt))
        fdtd.SetMaxTime((2**32 + 5)*dt)   # more timesteps than an int can count
        self.assertEqual(run()[1], 100)

    def test_closed_alpha_dump(self):
        # a dump of a closed cylindrical mesh says if it goes once around, the NF2FF needs it
        fdtd = openEMS(NrTS=10, EndCriteria=0, CoordSystem=1)
        fdtd.SetGaussExcite(1e9, 1e9)
        fdtd.SetBoundaryCond(['PEC'] * 6)
        csx = ContinuousStructure(CoordSystem=1)
        fdtd.SetCSX(csx)
        grid = csx.GetGrid()
        grid.SetDeltaUnit(1e-3)
        grid.SetLines('r', np.arange(11))
        grid.SetLines('a', np.linspace(-np.pi, np.pi, 17))
        grid.SetLines('z', np.arange(11))
        csx.AddExcitation('ex', 0, [0, 0, 1]).AddBox([3, 0, 3], [3, 0, 5])
        for name, a0, a1 in (('circle', -np.pi, np.pi), ('circle_0', 0, 2*np.pi), ('half', -np.pi/2, np.pi/2)):
            csx.AddDump(name, dump_type=0, dump_mode=1, file_type=1).AddBox([1, a0, 2], [8, a1, 2])
        fdtd.Run('sim', verbose=0)
        for name, lines, closed in (('circle', 16, True), ('circle_0', 16, True), ('half', 9, False)):
            with h5py.File(name + '.h5', 'r') as h:
                self.assertEqual(len(h['Mesh/alpha']), lines)
                self.assertEqual(bool(h['Mesh'].attrs['closed_alpha']), closed)

    def test_option_of_one_run_only(self):
        # an option is off again in the next run, also of the same object
        csx = self.fdtd.GetCSX()
        csx.AddExcitation('exc', exc_type=0, exc_val=[0, 0, 1]).AddBox([0, 0, -2], [0, 0, 2])
        csx.AddDump('Et', dump_type=0, file_type=1).AddBox([-2, -2, 0], [2, 2, 0])
        def output(sim, **kw):
            self.fdtd.Run(os.path.join(self.tmp.name, sim), **kw)
            legacy = None
            if os.path.exists('Et.h5'):
                with h5py.File('Et.h5', 'r') as h:
                    legacy = bool(h.attrs.get('legacy_fmt', False))
            return sorted(os.listdir()), legacy
        plain = output('plain')
        self.assertIn('Et.h5', plain[0])
        for option in ('legacyHDF5Dumps', 'no_simulation', 'disable_dumps', 'debug_material', 'debug_PEC',
                       'debug_operator', 'debug_boxes', 'debug_CSX', 'dump_statistics'):
            with self.subTest(option):
                self.assertNotEqual(output(option, **{option: True}), plain)
                self.assertEqual(output(option + '_off'), plain)

    def test_flush_to_zero_restored(self):
        # the engines flush denormals to zero during the run only, not in the calling process
        tiny = np.float32(1e-39)   # a float32 denormal
        if not tiny*np.float32(2) > 0:
            self.skipTest('denormals are flushed already')
        csx = self.fdtd.GetCSX()
        csx.AddExcitation('exc', exc_type=0, exc_val=[0, 0, 1]).AddBox([0, 0, -2], [0, 0, 2])
        self.fdtd.Run('sim', verbose=0)
        self.assertGreater(tiny*np.float32(2), 0)

    def test_mur_boundaries_that_meet(self):
        # where two Mur walls meet, E along the shared line must be close to E one cell further
        # on the wall
        self.fdtd.SetNumberOfTimeSteps(500)
        self.fdtd.SetBoundaryCond(['MUR', 'PEC', 'MUR', 'PEC', 'PEC', 'MUR'])
        csx = self.fdtd.GetCSX()
        csx.GetGrid().SetLines('z', np.linspace(-40, 40, 9))
        csx.AddExcitation('exc', exc_type=0, exc_val=[1, 1, 1]).AddBox([-10]*3, [10]*3)
        # points on the shared line along each axis, and a cell further on the wall
        points = [(0, [45, -50, 40], [45, -50, 30]),     # in the last cell of the line
                  (0, [-45, -50, 40], [-45, -50, 30]),   # in the first one
                  (1, [-50, 45, 40], [-40, 45, 40]),
                  (1, [-50, -45, 40], [-40, -45, 40]),
                  (2, [-50, -50, -15], [-50, -40, -15])]
        for k, (_, *pair) in enumerate(points):
            for i in range(2):
                csx.AddProbe('e{}_{}'.format(k, i), p_type=2).AddPoint(pair[i])
        self.fdtd.Run('sim', verbose=0)
        for k, (n, point, _) in enumerate(points):
            line, further = [np.abs(np.loadtxt('e{}_{}'.format(k, i), comments='%')[:, 1+n]).max() for i in range(2)]
            with self.subTest(point=point):
                self.assertAlmostEqual(line/further, 1, delta=0.02)

    def test_unstable_run(self):
        # a run whose fields overflow ends early and with an error, but its results are written
        self.fdtd.SetNumberOfTimeSteps(1000)
        self.fdtd.SetTimeStep(2e-11)   # over twice the largest stable one
        csx = self.fdtd.GetCSX()
        csx.AddExcitation('exc', exc_type=0, exc_val=[0, 0, 1]).AddBox([0, 0, -2], [0, 0, 2])
        csx.AddDump('Ef', dump_type=10, frequency=[1e9], file_type=1).AddBox([-50, -50, 0], [50, 50, 0])
        early = r'unstable.* before timestep \d{2,3},'
        with self.assertRaisesRegex(RuntimeError, early):
            self.fdtd.Run('sim', verbose=0)
        with h5py.File(os.path.join(self.tmp.name, 'sim', 'Ef.h5'), 'r') as h:
            self.assertIn('/FieldData/FD/f0', h)   # written after the last timestep
        self.fdtd.SetGaussExcite(1e8, 1e8)   # the energy is NaN already at its first evaluation
        with self.assertRaisesRegex(RuntimeError, early):
            self.fdtd.Run('sim', verbose=0)
        self.fdtd.SetSinusExcite(5e8)   # the overflow is within its first period, before the first steady state check
        with self.assertRaisesRegex(RuntimeError, early):
            self.fdtd.Run('sim', verbose=0)
        self.fdtd.SetNumberOfTimeSteps(90)   # less than one period: the run ends before that check
        with self.assertRaisesRegex(RuntimeError, 'unstable'):
            self.fdtd.Run('sim', verbose=0)


_NUM_THREADS_SCRIPT = """
import os, sys, time
from CSXCAD import ContinuousStructure
from openEMS.openEMS import openEMS
fdtd = openEMS(NrTS=20, EndCriteria=0)
fdtd.SetGaussExcite(1e9, 1e9)
fdtd.SetBoundaryCond(['PEC'] * 6)
csx = ContinuousStructure()
fdtd.SetCSX(csx)
grid = csx.GetGrid()
grid.SetDeltaUnit(1e-3)
for d in 'xyz':
    grid.SetLines(d, range(40))
csx.AddExcitation('ex', 0, [0, 0, 1]).AddBox([10, 10, 10], [10, 10, 12])
csx.AddDump('Et', dump_type=0, file_type=1).AddBox([0, 0, 0], [39, 39, 39])
before = len(os.listdir('/proc/self/task'))
# a CPU engine: a GPU runtime keeps threads of its own (run_testsuite.py --engine=gpu)
fdtd.Run(sys.argv[1], verbose=0, numThreads=2, engine='multithreaded')
assert os.path.isfile(os.path.join(sys.argv[1], 'Et.h5'))
# a joined thread can still be listed for a moment while the kernel tears it down
for n in range(50):
    extra = len(os.listdir('/proc/self/task')) - before
    if extra <= 2:
        break
    time.sleep(0.02)
print(extra)
"""


@unittest.skipUnless(os.path.isdir('/proc/self/task'), 'needs /proc/self/task')
class Test_NumThreads(unittest.TestCase):
    def test_dump_threads(self):
        # the field dump threads stay alive after the run: with numThreads=2 at most
        # one of them, plus the background dump writer
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, '-c', _NUM_THREADS_SCRIPT, tmp],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, check=True, cwd=tmp)
        self.assertLessEqual(int(out.stdout.split()[-1]), 2)


_FD_DUMP_SCRIPT = """
import os, sys
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS.openEMS import openEMS
fdtd = openEMS(NrTS=100, EndCriteria=0)
fdtd.SetGaussExcite(1e9, 1e9)
fdtd.SetBoundaryCond(['PEC'] * 6)
csx = ContinuousStructure()
fdtd.SetCSX(csx)
grid = csx.GetGrid()
grid.SetDeltaUnit(1e-3)
for d in 'xyz':
    grid.SetLines(d, np.linspace(-50, 50, 11))
csx.AddExcitation('ex', 0, [0, 0, 1]).AddBox([0, 0, -10], [0, 0, 10])
csx.AddDump('Ef', dump_type=10, frequency=[1e9], file_type=1).AddBox([-50, -50, 0], [50, 50, 0])
os.mkdir(sys.argv[1])
if sys.argv[2] == 'request':
    open(os.path.join(sys.argv[1], 'DUMP_FD'), 'w').close()
fdtd.Run(sys.argv[1], verbose=0)
"""


class Test_FDDumpRequest(unittest.TestCase):
    def test_dump_file(self):
        # DUMP_FD in sim_path: the FD dumps are written at the first timesteps and again, in place,
        # at the end, as without the request; the file is removed
        with tempfile.TemporaryDirectory() as tmp:
            f0, ids = [], set()
            for mode in ('request', 'none'):
                sim = os.path.join(tmp, mode)
                out = subprocess.run([sys.executable, '-c', _FD_DUMP_SCRIPT, sim, mode],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     universal_newlines=True, check=True, cwd=tmp)
                self.assertEqual('writing the frequency domain dumps' in out.stdout, mode == 'request')
                self.assertFalse(os.path.exists(os.path.join(sim, 'DUMP_FD')))
                with h5py.File(os.path.join(sim, 'Ef.h5'), 'r') as h:
                    f0.append(np.array(h['/FieldData/FD/f0']))
                    ids.add(h.attrs['data_id'])
        np.testing.assert_allclose(f0[0], f0[1], rtol=0, atol=1e-6*np.abs(f0[1]).max())
        self.assertEqual(len(ids), 2)


_SHEET_SCRIPT = """
import sys
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS.openEMS import openEMS
fdtd = openEMS(NrTS=10, EndCriteria=0)
fdtd.SetGaussExcite(1e9, 1e9)
fdtd.SetBoundaryCond(['PEC'] * 6)
csx = ContinuousStructure()
fdtd.SetCSX(csx)
grid = csx.GetGrid()
grid.SetDeltaUnit(1e-3)
for d in 'xyz':
    grid.SetLines(d, np.linspace(-10, 10, 21))
csx.AddExcitation('ex', 0, [0, 0, 1]).AddBox([0, 0, -2], [0, 0, 2])
sheet = csx.AddConductingSheet('sheet', conductivity=5.8e7, thickness=35e-6)
# curved: the z edges at (5, 0), (3, 4), ... lie on it
ids = [sheet.AddCylindricalShell([0, 0, -5], [0, 0, 5], radius=5, shell_width=0).GetID()]
# tilted (z = x) and flat (z = 0) open surfaces
for z in ([-8, 8, 8, -8], [0, 0, 0, 0]):
    ph = sheet.AddPolyhedron()
    for v in zip([-8, 8, 8, -8], [-8, -8, 8, 8], z):
        ph.AddVertex(*v)
    ph.AddFace([0, 1, 2])
    ph.AddFace([0, 2, 3])
    ids.append(ph.GetID())
print('ids', *ids)
fdtd.Run(sys.argv[1], verbose=0)
"""


class Test_ConductingSheet(unittest.TestCase):
    def test_only_in_a_mesh_plane(self):
        # the sheet model only for a sheet in a mesh plane: curved and tilted ones fall back to PEC
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, '-c', _SHEET_SCRIPT, os.path.join(tmp, 'sim')],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, check=True, cwd=tmp)
        curved, tilted, flat = out.stdout.split('ids')[1].split()[:3]
        pec = lambda i: any('(ID: {})'.format(i) in line and 'fallback to PEC' in line
                            for line in out.stderr.splitlines())
        self.assertTrue(pec(curved), out.stderr)
        self.assertTrue(pec(tilted), out.stderr)
        self.assertFalse(pec(flat), out.stderr)


_GPU_ENGINE_SCRIPT = """
import sys
from CSXCAD import ContinuousStructure
from openEMS.openEMS import openEMS
fdtd = openEMS(NrTS=10, EndCriteria=0)
fdtd.SetGaussExcite(1e9, 1e9)
fdtd.SetBoundaryCond(['PEC'] * 6)
csx = ContinuousStructure()
fdtd.SetCSX(csx)
grid = csx.GetGrid()
grid.SetDeltaUnit(1e-3)
for d in 'xyz':
    grid.SetLines(d, range(10))
csx.AddExcitation('ex', 0, [0, 0, 1]).AddBox([4, 4, 4], [4, 4, 6])
fdtd.Run(sys.argv[1], verbose=0, engine='gpu', **eval(sys.argv[2]))
"""


def _run_gpu_engine(tmp, kw, env):
    return subprocess.run([sys.executable, '-c', _GPU_ENGINE_SCRIPT, os.path.join(tmp, 'sim'), repr(kw)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, env=env, cwd=tmp)


class Test_GPUPlugins(unittest.TestCase):
    def test_broken_plugin_is_reported(self):
        # a file named like a plugin that is none: the GPU engine fails, and says which file and why
        with tempfile.TemporaryDirectory() as tmp:
            plugins = os.path.join(tmp, 'plugins')
            os.mkdir(plugins)
            bogus = os.path.join(plugins, 'openEMS_gpu_bogus' + ('.dll' if os.name == 'nt' else '.so'))
            open(bogus, 'w').close()
            env = dict(os.environ, OPENEMS_PLUGIN_PATH=plugins)
            out = _run_gpu_engine(tmp, {}, env)
        # a backend built into libopenEMS (Metal, HIP with OPENEMS_GPU_PLUGINS=OFF) may run
        if ('backend: Metal' in out.stdout) or ('backend: HIP' in out.stdout):
            self.skipTest('a built-in GPU backend is used')
        self.assertIn(bogus, out.stderr)
        self.assertIn('no GPU backend with a usable device', out.stderr)

    def test_unknown_gpu_device(self):
        # a device number beyond the list is an error that shows the list
        with tempfile.TemporaryDirectory() as tmp:
            out = _run_gpu_engine(tmp, {'gpu_device': 99}, os.environ)
        self.assertIn('--gpu-device=99, but there', out.stderr)


_DEBYE_PML_SCRIPT = """
import sys
import numpy as np
from CSXCAD import ContinuousStructure
from CSXCAD.CSProperties import CSPropDebyeMaterial
from openEMS.openEMS import openEMS
for i, (options, steps, bc, lines, bodies, exc) in enumerate(eval(sys.argv[2])):
    verbose = options.pop('verbose', 1)
    fdtd = openEMS(NrTS=steps, EndCriteria=0, **options)
    fdtd.SetGaussExcite(5e9, 5e9)
    fdtd.SetBoundaryCond(bc)
    csx = ContinuousStructure(CoordSystem=options.get('CoordSystem', 0))
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    for d, l in zip('xyz', lines):
        grid.SetLines(d, l)
    # along the edges of a line, a face or a box; the probe is at the last point given
    csx.AddExcitation('ex', 0, [float(a!=b) for a, b in zip(*exc[:2])]).AddBox(*exc[:2], priority=9)
    csx.AddProbe('et', p_type=2).AddPoint(exc[-1])
    for k, (eps, poles, kappa, start, stop) in enumerate(bodies):
        if poles:
            mat = CSPropDebyeMaterial(csx.GetParameterSet(), order=len(poles))
            csx.AddProperty(mat)
        else:
            mat = csx.AddMaterial('plain')
        # half of each value, with a weight function of 2
        mat.SetMaterialProperty(epsilon=np.divide(eps, 2), kappa=kappa)
        mat.SetMaterialWeight(epsilon='2')
        for o, (delta, tau) in enumerate(poles):
            mat.SetDispersiveMaterialProperty(o, eps_delta=np.divide(delta, 2),
                                              eps_relax=np.divide(tau, 2))
            mat.SetDispersiveMaterialWeight(o, eps_delta='2', eps_relax='2')
        mat.AddBox(start, stop, priority=k)
    print('case', flush=True)
    # two threads for the setup alone
    fdtd.Run('%s_%d' % (sys.argv[1], i), verbose=verbose, numThreads=2 if steps==1 else 1)
"""


def _run_debye_pml(cases):
    """ for each case the frequency shift (Hz), once for each time it is worked out, and time and
    field of its probe """
    with tempfile.TemporaryDirectory() as tmp:
        sim = os.path.join(tmp, 'sim')
        out = subprocess.run([sys.executable, '-c', _DEBYE_PML_SCRIPT, sim, repr(cases)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, check=True, cwd=tmp)
        shifts = [[float(v) for v in re.findall(r'Frequency shift: (\S+)', text)]
                  for text in out.stdout.split('case')[1:]]
        fields = [np.loadtxt('%s_%d/et' % (sim, i), comments='%', ndmin=2)
                  for i in range(len(cases))]
    return shifts, fields


class Test_DebyePML(unittest.TestCase):
    foam = (1.2, [(15, 50e-12)], 0)
    P8 = ['PML_8']*2

    @staticmethod
    def Q(lines, cells):
        # the default grading: kappa/eps0 in the middle of each cell of a PML that begins at the first
        # of the lines (mm), and the widths of the cells
        depth = np.abs(np.subtract(lines[:cells + 1], lines[cells]))
        middle, cell = (depth[1:] + depth[:-1])/2, depth[0]/cells
        return (C0*np.log(1e6)*np.log(2.5)/(2e-3*cell*(2.5**cells - 1))*2.5**(middle/cell),
                -np.diff(depth))

    def shift(self, material, bc, lines, ends=False):
        # the rule of Operator_Ext_UPML::CalcFrequencyShift(), its rounding of the material, too. Q is
        # the mean over the lines or 3.5 times the PMLs; for a body that ends in a PML the largest one
        Q, widths = np.concatenate([self.Q(l, int(b[4:])) for b, l in zip(bc, (lines, lines[::-1]))
                                    if b != 'PEC'], axis=1)
        Q = Q.max() if ends else (Q*widths).sum()/min(lines[-1] - lines[0], 3.5*widths.sum())
        w = 1e4*1.05**np.arange(472)
        eps_inf, *poles = np.exp(np.round(1e4*np.log(np.hstack([material[0], *material[1]])))/1e4)
        eps = (eps_inf + 1)/2 + sum(d/(1 + 1j*w*tau) for d, tau in zip(poles[::2], poles[1::2]))
        root = np.sqrt(np.maximum(Q*Q + 4*w*(Q*np.tan(-np.angle(eps)/2) - w), Q*Q))
        return 1.5*(root.max() - Q)/2/(2*np.pi)

    def test_frequency_shift(self):
        foam, plain, P8, P0 = self.foam, (3, [], 0), self.P8, ['PML_8', 'PEC']
        cases, expected = [], []

        def add(shifts, axis, bc, lines, *bodies, **options):
            # bodies: material, from and to along the axis of the PML, along the next two axes
            turn = lambda v: [v[(a - axis) % 3] for a in range(3)]
            grid = [lines, list(range(4)), list(range(5))]
            cases.append((options, 1, sum(turn([bc, ['PEC']*2, ['PEC']*2]), []), turn(grid),
                          [mat + (turn([p, q, r]), turn([P, Q, R]))
                           for mat, (p, P), (q, Q), (r, R) in bodies],
                          [turn([l[0] for l in grid]), turn([l[-1] for l in grid])]))
            expected.append(shifts)

        def through(mat, axis, bc, lines, *box):
            add([self.shift(mat, bc, lines)], axis, bc, lines, (mat,) + box)

        def ends(mat, axis, bc, lines, *box, **options):
            add([self.shift(mat, bc, lines, ends=True)], axis, bc, lines, (mat,) + box, **options)

        even, slab = list(range(41)), ((0, 3), (0, 1))
        uneven = (np.arange(81) + 0.3*np.sin(np.arange(81))).round(6).tolist()
        # through PMLs of different thickness
        through(foam, 2, ['PML_4', 'PML_10'], uneven, (0, 80), *slab)
        # only the last edge of the lower PML, only the first one of the upper PML
        ends(foam, 0, P8, even, (7.4, 32), *slab)
        ends(foam, 0, P8, even, (8, 32.6), *slab)
        # nothing to print; a Debye material that only touches the PMLs from inside or outside, or is
        # beside the mesh
        add([], 0, P8, even, (plain, (0, 40), *slab))
        add([], 0, P8, even, (foam, (0, 40), *slab), verbose=0)
        add([0], 1, P8, even, (foam, (8, 32), *slab))
        add([0], 2, P8, even, (foam, (-2, 0), *slab), (foam, (40, 42), *slab))
        add([0], 0, P8, even, (foam, (0, 40), (3.2, 5), (0, 3)))
        # below another material; worked out once for six PMLs, from no line beyond the mesh (these have
        # the coordinate 0)
        cases.append(({}, 1, ['PML_4']*6, [list(range(1, 15))]*3,
                      [foam + ([0]*3, [14]*3), plain + ([0.5]*3, [14]*3)], [[6]*3, [7]*3]))
        expected.append([0])
        # the first and the last line of the mesh along z; some columns
        for k in (0, 4):
            through(foam, 0, P8, even, (0, 40), (0, 3), (k - 0.2, k + 0.2))
        for i, k in ((2, 0), (3, 1), (0, 4), (1, 4)):
            through(foam, 2, P8, even, (0, 40), (i - 0.2, i + 0.2), (k - 0.2, k + 0.2))
        # only edges across the axis of the PML, with other values along the other directions
        mat = ([9, 1.2, 9], [([1, 15, 1], [9e-12, 50e-12, 9e-12])], 0)
        add([self.shift(foam, P0, even)], 0, P0[::-1], even, (mat, (0, 40), (1.4, 1.6), (0.8, 1.2)))
        add([self.shift(foam, P0, even, ends=True)], 0, P0, even, (mat, (0, 5), (1.4, 1.6), (0.8, 1.2)))
        # three timesteps are 5.78 ps: a pole just above; a pole of exactly three timesteps
        through((1.2, [(15, 50e-12), (0.9, 5.9e-12)], 0), 0, P8, even, (0, 40), *slab)
        ends((1.2, [(15, 3*2**-40)], 0), 0, P8, even, (0, 5), *slab, TimeStep=2**-40)
        # a pole without strength makes no other material, which would end in the PML
        add([self.shift(foam, P0, even)], 0, P0, even, (foam, (0, 40), *slab),
            ((1.2, foam[1] + [(0, 50e-12)], 0), (0, 4), *slab))
        # materials that need the first and the last frequency that is looked at
        through((1.2, [(10, 100)], 0), 0, P8, even, (0, 40), *slab)
        ends((1.2, [(15, 3.4e-14)], 0), 0, P8, [k/1000 for k in even], (0, 0.005), *slab)
        # a wedge with PMLs along alpha, whose cells are 1 mm wide at the second line in r; only the
        # last cell of a closed circle
        cases.append(({'CoordSystem': 1}, 1, ['PEC']*2 + P8 + ['PEC']*2,
                      [[0, 10, 20], [0.1*k for k in range(41)], list(range(4))],
                      [foam + ([0, 0, 0], [20, 4, 3])], [[10, 2, 1], [10, 2, 2]]))
        cases.append(({'CoordSystem': 1}, 1, ['PEC']*4 + P8,
                      [[5, 6, 7], np.linspace(0, 2*np.pi, 17).tolist(), even],
                      [foam + ([5, 6, 0], [7, 6.2, 40])], [[6, 1, 1], [6, 1, 2]]))
        expected += [[self.shift(foam, P8, even)]]*2

        shifts, _ = _run_debye_pml(cases)
        for i, (found, shift) in enumerate(zip(shifts, expected)):
            np.testing.assert_allclose(found, shift, rtol=1e-5, err_msg='case %d' % i)

    def test_field_in_a_pml(self):
        # from the first to the 5th line of a PML a wave in a material that fills everything has to
        # follow s = 1 + Q/(jw + alpha)
        z, two = list(range(-8, 41)), (1.2, [(4, 50e-12), (4, 200e-12)], 0)
        _, fields = _run_debye_pml(
            [({}, 2000, ['PEC']*2 + ['PMC']*2 + self.P8, [list(range(3))]*2 + [z],
              [two + ([0, 0, -8], [2, 2, 40])], [[0, 1, 10], [2, 1, 10], [0.5, 1, line]])
             for line in (32, 36)])
        w = 2*np.pi*np.arange(5e8, 8.1e9, 5e8)
        first, fifth = [np.exp(-1j*np.outer(w, field[:, 0])) @ field[:, 1] for field in fields]
        Q, alpha = self.Q(z[::-1], 8)[0][4:].mean(), 2*np.pi*self.shift(two, self.P8, z)
        index = np.sqrt(two[0] + sum(delta/(1 + 1j*w*tau) for delta, tau in two[1]))
        wave = np.exp(-1j*w*index/C0*4e-3*(1 + Q/(1j*w + alpha)))
        np.testing.assert_allclose(fifth/first/wave, 1, atol=0.03)

    def test_multigrid(self):
        # The outer grid is built twice, as the inner one allows a longer timestep: poles of 4 ps are
        # long enough only for the second one. There one body gets its only pole, and the other one
        # a smaller shift. The shift is worked out once for each timestep, for all PMLs. The run ends
        # with an error if the fields overflow
        z, alpha = list(range(21)), np.linspace(0, 2*np.pi, 33).tolist()
        r = [4, 5, 6, 7, 8, 8.4, 8.8, 9.2, 9.6, 10, 10.4, 10.8]
        short, both = (4, [(400, 4e-12)], 0), (4, [(400, 4e-12), (400, 50e-12)], 0)
        outer = [both + ([8.4, alpha[12], 3], [10, alpha[16], 9]),
                 short + ([8.4, alpha[3], 3], [10, alpha[9], 9]),
                 (4, [(1, 1e-9)], 0, [8.4, alpha[3], 9], [10, alpha[9], 11])]
        inner = [self.foam + ([4, alpha[3], 3], [6, alpha[9], 9])]
        shifts, _ = _run_debye_pml(
            [({'CoordSystem': 1, 'MultiGrid': [7.5]}, 100, ['PEC']*4 + self.P8, [r, alpha, z],
              bodies, [[9.2, alpha[6], 9], [9.2, alpha[6], 11]]) for bodies in (outer, inner)])
        for found, mats in zip(shifts, (((4, both[1][1:]), both), (self.foam, self.foam))):
            np.testing.assert_allclose(found, [self.shift(mat, self.P8, z, ends=True)
                                               for mat in mats], rtol=1e-5)

    def test_metal_in_a_pml(self):
        # a pole changes the field at a good conductor by 0.4 %, also in a PML, which leaves these
        # voltages out; the second body gives both models the same frequency shift
        cases, pole = [], [(40, 50e-12)]
        for n in range(3):
            turn = lambda v: v[n:] + v[:n]
            for poles in (pole, []):
                cases.append(({}, 400, sum(turn([['PEC']*2]*2 + [self.P8]), []),
                              turn([list(range(9))]*2 + [list(range(21))]),
                              [(4, poles, 2500, turn([0, 3, 0]), turn([8, 4, 20])),
                               (4, pole, 0, turn([0, 7, 0]), turn([8, 8, 20]))],
                              [turn([4, 6, 10]), turn([4, 6, 11]), turn([4, 4, 14])]))
        fields = _run_debye_pml(cases)[1]
        for field, other in zip(fields[::2], fields[1::2]):
            largest = np.abs(other).max(axis=0)
            np.testing.assert_allclose(field/largest, other/largest, atol=0.01)

    def test_echo(self):
        # against a box that is 10 cells larger on each side of x and y. Where the PMLs overlap, the
        # components along them are exact, the third one nearly
        cases = []
        for stop in ([4, 4, 1], [3, 3, 2]):
            for more in (0, 10):
                xy = list(range(-8 - more, 15 + more))
                cases.append(({}, 600, self.P8*2 + ['PEC']*2, [xy, xy, list(range(4))],
                              [self.foam + ([xy[0]]*2 + [0], [xy[-1]]*2 + [3])],
                              [[3, 3, 1], stop, [1.5, 1.5, 1.5]]))
        fields = _run_debye_pml(cases)[1]
        for field, larger, limit in zip(fields[::2], fields[1::2], (3e-4, 0.03)):
            larger = larger[:, 1:]
            np.testing.assert_allclose(field[:, 1:], larger, atol=limit*np.abs(larger).max())


if __name__ == '__main__':
    unittest.main()
