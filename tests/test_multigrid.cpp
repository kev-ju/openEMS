/*
*	Copyright (C) 2026 Kevin Juszczyk
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

/*
  Test for the coupling of the grids of a cylindrical multi-grid with two levels on a mesh graded in alpha:
  a grid gives voltages to its sub-grid and gets currents from it. The coupling neither creates nor loses
  energy if the sum of voltage*current is the same on both sides for any fields. A field that does not
  depend on alpha has to arrive as it is, a static field without a curl. A conductor over the split radius
  must not be torn: on its line both grids have the same voltage. The cells beside it have to be as wide as
  the currents that flow into them, or the fields grow at the timestep that the grids choose. The currents of
  poles and lumped elements, which make a conductor, too, have to be those of the formulas for them.

  Build with -DOPENEMS_BUILD_TESTS=ON and run it through ctest. Exits non-zero and prints
  "FAIL: ..." per failed check.
*/

#include "FDTD/engine.h"
#include "FDTD/excitation.h"
#include "FDTD/extensions/operator_ext_debyematerial.h"
#include "FDTD/extensions/operator_ext_excitation.h"
#include "FDTD/extensions/operator_ext_lorentzmaterial.h"
#include "FDTD/extensions/operator_ext_lumpedRLC.h"
#include "FDTD/operator_cylindermultigrid.h"
#include "tools/constants.h"

#include "ContinuousStructure.h"
#include "CSPrimBox.h"
#include "CSPropDebyeMaterial.h"
#include "CSPropLorentzMaterial.h"
#include "CSPropLumpedElement.h"
#include "CSPropMaterial.h"
#include "CSPropMetal.h"

#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <random>
#include <string>

static int failures = 0;

static void check(double value, double expected, const std::string& what)
{
	if (std::fabs(value-expected)<1e-5)
		return;
	std::cout << "FAIL: " << what << ": " << value << ", expected " << expected << std::endl;
	++failures;
}

// What crosses the split radius: nothing, the bodies of AddConductors() or those of AddPoles()
enum Bodies {NONE, CONDUCTORS, POLES};

// The lumped elements of AddPoles(), one mesh cell long, from the r line r on alpha line a. On the
// lines 0 (only on the full circle) and 6 one along r makes a conductor, on line 2 a strip. The cells
// on these lines are wider on the split radius (r = 10): they have 1.623 and 1.212 times their
// capacity. The elements along z there are resistors far above and far below the impedance of the cell,
// capacitors 5 % below (two) and 5 % above the capacity of the wider cell, one of them with a resistor
// in the same place. Around the first resistor one along r, one beside it in r and one in alpha.
struct Element
{
	int dir;
	double r;
	unsigned int a, z;
	bool series;
	double R, L, cells;   // cells: the capacity in cells
};
static const Element elements[] = {
	{2, 10, 6, 1, true, 1e5, 0, 0}, {0, 9, 0, 1, true, 100, 0, 0}, {0, 9, 6, 1, true, 100, 0, 0},
	{2, 10, 6, 0, false, 0, 0, 1.623/1.05}, {2, 10, 6, 0, true, 100, 0, 0},
	{2, 10, 6, 2, false, 100, 1e-6, 1.623/1.05}, {2, 10, 2, 2, false, 0, 0, 1.212/0.95},
	{0, 10, 6, 1, true, 100, 0, 0}, {2, 11, 6, 1, true, 100, 0, 0}, {2, 10, 7, 1, true, 100, 0, 0},
	{2, 10, 2, 0, true, 1e-3, 0, 0}};

// The coupling of a grid and its sub-grid on r lines next to each other; pmc: magnetic side walls of an open
// mesh
static void CheckLevel(const Operator_CylinderMultiGrid* op, Engine* base, bool open, const bool pmc[2],
                       Bodies bodies, const std::string& name)
{
	Engine* sub = base->GetSubGridEngine();
	const unsigned int r = op->GetSplitPos()-1;
	const unsigned int cells = op->GetNumberOfLines(1, true) - (open ? 1 : 2), subCells = cells/2;
	std::mt19937 gen(1);
	std::uniform_real_distribution<float> random(-1, 1);
	// the alpha voltages with the z currents, the z voltages with the alpha currents
	for (int n=1; n<3; ++n)
	{
		// no z voltage and no alpha current on a side wall, no z current in the first cell beside a
		// magnetic one
		for (unsigned int a=(open && n==2); a<cells; ++a)
			base->SetVolt(n, r, a, 1, random(gen));
		for (unsigned int a=(n==2) ? open : pmc[0]; a<subCells-(n==1 && pmc[1]); ++a)
			sub->SetCurr(3-n, r-1, a, 1, random(gen));
		// the last two lines of a closed mesh repeat the first two
		for (unsigned int a=0; !open && a<2; ++a)
		{
			base->SetVolt(n, r, cells+a, 1, base->GetVolt(n, r, a, 1));
			sub->SetCurr(3-n, r-1, subCells+a, 1, sub->GetCurr(3-n, r-1, a, 1));
		}
		base->SyncSubGridVoltages();
		base->SyncSubGridCurrents();
		double power = 0, subPower = 0;
		for (unsigned int a=0; a<cells; ++a)
			power += base->GetVolt(n, r, a, 1)*base->GetCurr(3-n, r-1, a, 1);
		for (unsigned int a=0; a<subCells; ++a)
			subPower += sub->GetVolt(n, r, a, 1)*sub->GetCurr(3-n, r-1, a, 1);
		check(subPower, power,
		      name + (n==1 ? "alpha voltages * z currents" : "z voltages * alpha currents"));
		if (!open)   // the line after the last cell is the first line
		{
			check(sub->GetVolt(n, r, subCells, 1), sub->GetVolt(n, r, 0, 1),
			      name + "voltage after the last cell");
			check(base->GetCurr(3-n, r-1, cells, 1), base->GetCurr(3-n, r-1, 0, 1),
			      name + "current after the last cell");
		}
	}

	// the capacity of a z edge on the split radius: the outer half of its cell has the width of the
	// line, the inner one that of the currents that it gets from the sub-grid if this is more
	for (unsigned int a=0; a<subCells+2*!open; ++a)
		sub->SetCurr(1, r-1, a, 1, op->GetInnerOperator()->GetDiscDelta(1, a, true));
	base->SyncSubGridCurrents();
	const unsigned int lines = cells + (!open || bodies==POLES);   // the wedge with poles ends without a wall
	for (unsigned int i=3*open; (bodies!=CONDUCTORS) && (i<3*lines); ++i)
	{
		const unsigned int a = i/3;
		unsigned int pos[3] = {r, a, i%3};
		const double r1 = op->GetDiscLine(0, r-1, true), r2 = op->GetDiscLine(0, r);
		const double r3 = op->GetDiscLine(0, r, true);
		const double outer = op->GetDiscDelta(1, a, true);
		const double inner = std::max(outer, (double)base->GetCurr(1, r-1, a, 1));
		const double area = ((r3*r3-r2*r2)*outer + (r2*r2-r1*r1)*inner)/2;
		const bool isLarger = (bodies==POLES) && (a==2) && (pos[2]==2);   // the capacitor
		const double C = EPS0*(isLarger ? 1.212/0.95*10*outer : area)/op->GetEdgeLength(2, pos);
		check((1+op->GetVV(2, pos))/2/op->GetVI(2, pos)*op->GetTimestep()/C, 1,
		      name + "capacity on line " + std::to_string(a) + ", " + std::to_string(pos[2]));
	}
	if (open)
	{
		check(op->GetVV(2, r, 0, 1), 0, name + "z edge in the wall");
		check(sub->GetVolt(2, r, 0, 1), 0, name + "z voltage on the first wall");
		check(sub->GetVolt(2, r, subCells, 1), 0, name + "z voltage on the last wall");
	}
	// the lumped elements of this grid keep their values
	for (const Element& e : elements)
	{
		const unsigned int pos[3] = {(unsigned int)e.r-1, e.a, e.z};
		if ((bodies!=POLES) || (pos[0]<r) || !(e.series || e.L>0))
			continue;
		const double vv = op->GetVV(e.dir, pos[0], e.a, e.z), vi = op->GetVI(e.dir, pos[0], e.a, e.z);
		double current = 0;
		for (size_t i=0; i<op->GetNumberOfExtentions(); ++i)
			current += op->GetExtension(i)->GetEdgeCurrent(e.dir, pos, 0.05);
		const std::string what = name + "element at " + std::to_string(e.r) + ", " + std::to_string(e.a)
		                         + ", " + std::to_string(e.z);
		check(current/vi*(e.series ? e.R : 0.1*e.L/op->GetTimestep()), 1, what);
		check((1-vv)/vi*e.R, !e.series, what + ", resistance in parallel");
	}

	// a static field: the alpha voltages are the differences of the z voltages, for the sub-grid, too
	for (unsigned int a=0; a<cells-open; ++a)
		base->SetVolt(1, r, a, 1, base->GetVolt(2, r, a+1, 1)-base->GetVolt(2, r, a, 1));
	base->SyncSubGridVoltages();
	for (unsigned int a=0; a<subCells-open; ++a)
		check(sub->GetVolt(1, r, a, 1), sub->GetVolt(2, r, a+1, 1)-sub->GetVolt(2, r, a, 1),
		      name + "static field in cell " + std::to_string(a));
	if ((bodies!=NONE) || !open)
	{
		// the share of the lines beside each line of both grids, but for those beside a conductor
		const bool poles = bodies==POLES, none = bodies==NONE;
		const bool below[6] = {none, none, poles || none, none, true, !poles};
		const bool above[6] = {none, true, true, !poles, true, true};
		for (int h=open; h<int(subCells); ++h)
		{
			double line[5], volt[5];   // the two lines before it, itself, the two after it
			for (int k=0; k<5; ++k)
			{
				const int turn = open ? 0 : (2*h+k>=2+int(cells)) - (2*h+k<2);
				const unsigned int a = 2*h+k-2-turn*int(cells);
				line[k] = op->GetDiscLine(1, a) + 2*PI*turn;
				volt[k] = base->GetVolt(2, r, a, 1);
			}
			const double width = line[4]-line[0];
			check(sub->GetVolt(2, r, h, 1), volt[2] + below[h]*(line[1]-line[0])/width*(volt[1]-volt[2])
			      + above[h]*(line[4]-line[3])/width*(volt[3]-volt[2]),
			      name + "z voltage on line " + std::to_string(h));
		}
	}
	if (bodies!=NONE)
	{
		if (open)
			return;
		// further inside the dumps get the currents without regard to conductors
		for (unsigned int a=0; a<subCells+2; ++a)
			sub->SetCurr(1, r-2, a, 1, op->GetInnerOperator()->GetDiscDelta(1, a, true));
		base->InterpolateFromSubGrid();
		for (unsigned int a=0; a<cells; ++a)
			check(base->GetCurr(1, r-2, a, 1)/op->GetDiscDelta(1, a, true), 1,
			      name + "alpha current for the dumps on line " + std::to_string(a));
		return;
	}

	// a z voltage that does not depend on alpha stays so, but beside an electric side wall, where it falls
	// to 0
	for (unsigned int a=open; a<cells+2*!open; ++a)
		base->SetVolt(2, r, a, 1, 1);
	base->SyncSubGridVoltages();
	for (unsigned int a=0; a<subCells; ++a)
		if (!(open && !pmc[0] && a==1) && !(open && !pmc[1] && a==subCells-1))
			check(sub->GetVolt(2, r, a, 1), !(open && a==0),
			      name + "uniform z voltage on line " + std::to_string(a));
}

// A box between two alpha lines, from r0 to the outer split radius or to r1
static void AddBox(ContinuousStructure& csx, CSProperties* prop, double r0, int a0, int a1, double z0,
                   double z1, double r1=10)
{
	csx.AddProperty(prop);
	CSPrimBox* box = new CSPrimBox(csx.GetParameterSet(), prop);
	CSRectGrid* grid = csx.GetGrid();
	const double coords[6] = {r0, r1, grid->GetLine(1, a0), grid->GetLine(1, a1), z0, z1};
	for (int n=0; n<6; ++n)
		box->SetCoord(n, coords[n]);
}

// Metal on the alpha line 0 (the seam) and on line 4, from where it goes on to line 5 on the split radius, on
// the first and the last z line. Between the lines 6 and 8, from z = 1 on, a strip with losses; between 2 and
// 3 one of a high permittivity. The background has losses, too: at the frequency freq 1 V/m drives
// 6.3e-11 A/m^2 * freq/Hz in it. On the edge of a strip and in the half cell beside it, it is on average 5.3
// times as much on line 6 and on line 2, but only 4.7 times on line 8.
static void AddConductors(ContinuousStructure& csx, double freq)
{
	csx.GetBackgroundMaterial()->SetKappa(3e-11*freq);
	CSPropMaterial* lossy = new CSPropMaterial(csx.GetParameterSet());
	lossy->SetKappa(5.4e-10*freq);
	AddBox(csx, lossy, 9, 6, 8, 1, 3);
	CSPropMaterial* dielectric = new CSPropMaterial(csx.GetParameterSet());
	dielectric->SetEpsilon(12.3);
	dielectric->SetKappa(3e-11*freq);
	AddBox(csx, dielectric, 9, 2, 3, 0, 3);
	AddBox(csx, new CSPropMetal(csx.GetParameterSet()), 9, 0, 0, 0, 0);
	AddBox(csx, new CSPropMetal(csx.GetParameterSet()), 9, 4, 4, 3, 3);
	AddBox(csx, new CSPropMetal(csx.GetParameterSet()), 10, 4, 5, 3, 3);
}

// The currents of these bodies are not in the coefficients of the operator. At the frequency freq the
// magnitudes of the currents of a strip of a Drude metal, that of its permittivity of 1 and that of its
// pole, add up to 5.5 between the lines 2 and 3 and to 4.5 between 8 and 9, over the current of the air
// beside it. On line 6 there is a resistor along r. Beside line 10 a strip has the losses of a Debye
// pole and of a conductivity: the magnitudes add up to 5.3 times the current of the air beside it. On
// the split radius, wires along alpha touch the side walls.
static void AddPoles(ContinuousStructure& csx, double freq, bool open)
{
	for (int strong=0; strong<2; ++strong)
	{
		CSPropLorentzMaterial* drude = new CSPropLorentzMaterial(csx.GetParameterSet());
		drude->SetDispersionOrder(1);
		drude->SetEpsPlasmaFreq(0, freq*std::sqrt(strong ? 4.5 : 3.5));
		AddBox(csx, drude, 9, strong ? 2 : 8, strong ? 3 : 9, 1, 2);
	}
	CSPropDebyeMaterial* debye = new CSPropDebyeMaterial(csx.GetParameterSet());
	debye->SetDispersionOrder(1);
	debye->SetEpsDelta(0, 5);
	debye->SetEpsRelaxTime(0, 1/(2*PI*freq));
	debye->SetKappa(2.4e-10*freq);
	AddBox(csx, debye, 9, 10, 11, 0, 3);
	for (int z=0; open && (z<4); ++z)
		for (int a=0; a<12; a+=11)
			AddBox(csx, new CSPropMetal(csx.GetParameterSet()), 10, a, a+1, z, z);
	for (const Element& e : elements)
	{
		if (open && (e.a==0))
			continue;
		CSPropLumpedElement* element = new CSPropLumpedElement(csx.GetParameterSet());
		element->SetDirection(e.dir);
		element->SetCaps(false);
		element->SetLEtype(e.series ? CSPropLumpedElement::SERIES : CSPropLumpedElement::PARALLEL);
		if (e.R>0)
			element->SetResistance(e.R);
		if (e.L>0)
			element->SetInductance(e.L);
		if (e.cells>0)   // the cells of the lines 2 and 6 on the split radius are 1.15 and 0.9 of 12 parts wide
			element->SetCapacity(e.cells*EPS0*10*(e.a==2 ? 1.15 : 0.9)*(open ? 2 : 2*PI)/12);
		AddBox(csx, element, e.r, e.a, e.a, e.z, e.z+(e.dir==2), e.r+(e.dir==0));
	}
}

// A multi-grid with two levels on a mesh graded in alpha: the full circle or a wedge (open); maxFreq: highest
// frequency of the excitation, 0: it does not tell
static void TestCoupling(Engine_Types::EngineType type, bool open, bool lowerPMC, bool upperPMC,
                         Bodies bodies=NONE, double maxFreq=1e7)
{
	const double dT = 1e-10;
	const double width[12] = {1, 1.5, 0.8, 1.2, 1, 0.7, 1.1, 1.3, 0.9, 1.4, 0.6, 0.5};   // sum: 12
	ContinuousStructure csx;
	csx.SetCoordInputType(CYLINDRICAL);
	for (int n=0; n<18; ++n)
		csx.GetGrid()->AddDiscLine(0, 1+n);
	for (int n=0; n<4; ++n)
		csx.GetGrid()->AddDiscLine(2, n);
	double alpha = 0;
	csx.GetGrid()->AddDiscLine(1, alpha);
	for (double w : width)
		csx.GetGrid()->AddDiscLine(1, alpha += w*(open ? 2 : 2*PI)/12);
	if (bodies==CONDUCTORS)
		AddConductors(csx, (maxFreq>0) ? maxFreq/10 : 0.5/dT/10);
	else if (bodies==POLES)
		AddPoles(csx, maxFreq/10, open);

	Excitation exc;
	exc.SetupDiracPulse(maxFreq);
	std::unique_ptr<Operator> op(Operator_CylinderMultiGrid::New({5.5, 10.5}));
	op->SetExcitationSignal(&exc);
	op->SetEngineType(type);
	op->SetTimestep(dT);
	op->AddExtension(new Operator_Ext_Excitation(op.get()));
	if (bodies==POLES)
	{
		op->AddExtension(new Operator_Ext_LumpedRLC(op.get()));
		op->AddExtension(new Operator_Ext_LorentzMaterial(op.get()));
		op->AddExtension(new Operator_Ext_DebyeMaterial(op.get()));
	}
	op->SetGeometryCSX(&csx);
	const int bcZ = bodies ? -1 : 0;   // no wall: the conductors are on the outermost z lines
	const int bcLast = (open && bodies==POLES) ? -1 : upperPMC;
	int bc[6] = {0, 0, lowerPMC, bcLast, bcZ, bcZ};   // 0: electric, 1: magnetic, -1: no wall
	op->SetBoundaryCondition(bc);
	op->CalcECOperator();
	std::unique_ptr<Engine> engine(op->CreateEngine());

	const bool pmc[2] = {open && lowerPMC, open && upperPMC};
	const std::string name = std::string(Engine_Types::GetTypeName(type))
	                         + (open ? ", wedge" : ", full circle")
	                         + ", magnetic walls " + std::to_string(lowerPMC) + std::to_string(upperPMC)
	                         + (bodies==CONDUCTORS ? ", conductors" : bodies==POLES ? ", poles" : "")
	                         + (maxFreq>0 ? "" : " (timestep)") + ", level ";
	const Operator_CylinderMultiGrid* outer = static_cast<Operator_CylinderMultiGrid*>(op.get());
	CheckLevel(outer, engine.get(), open, pmc, bodies, name + "0: ");
	const Operator_CylinderMultiGrid* inner =
	    static_cast<Operator_CylinderMultiGrid*>(outer->GetInnerOperator());
	CheckLevel(inner, engine->GetSubGridEngine(), open, pmc, NONE, name + "1: ");
}

// A wire over the split radius of a wedge whose cells are five times as wide along alpha and z as along
// r: with its currents alone, the fields would overflow within 800 of the timesteps that the grids
// choose
static void TestTimestep()
{
	ContinuousStructure csx;
	csx.SetCoordInputType(CYLINDRICAL);
	for (int n=0; n<10; ++n)
		csx.GetGrid()->AddDiscLine(0, 10+0.2*n);
	for (int n=0; n<9; ++n)
		csx.GetGrid()->AddDiscLine(1, 0.1*n);
	for (int n=0; n<4; ++n)
		csx.GetGrid()->AddDiscLine(2, n);
	AddBox(csx, new CSPropMetal(csx.GetParameterSet()), 10, 4, 4, 1, 1, 12);
	Excitation exc;
	exc.SetupDiracPulse(1e7);
	std::unique_ptr<Operator> op(Operator_CylinderMultiGrid::New({10.9}));
	op->SetExcitationSignal(&exc);
	op->SetEngineType(Engine_Types::BASIC);
	op->AddExtension(new Operator_Ext_Excitation(op.get()));
	op->SetGeometryCSX(&csx);
	int bc[6] = {0, 0, 0, 0, 0, 0};
	op->SetBoundaryCondition(bc);
	op->CalcECOperator();
	std::unique_ptr<Engine> engine(op->CreateEngine());
	engine->SetVolt(2, 6, 3, 1, 1);
	engine->IterateTS(2000);
	double largest = 0;
	for (unsigned int r=5; r<10; ++r)
		for (unsigned int a=0; a<9; ++a)
			for (unsigned int z=0; z<4; ++z)
				largest = std::max(largest, std::fabs((double)engine->GetVolt(2, r, a, z)));
	check(largest<1, 1, "a field beside a wire does not grow at the timestep of the grids");
}

// Cells that are thin along one direction only. The formula for the timestep adds four terms then, each
// of them 1/(width of the thinnest cell * mean width of it and the cell beside it). At the border of a
// mesh, three of them are for the outer side: beside the first cell of a mesh there is only itself, at
// the split radius, where the outer grid begins, there is the last cell inside. Along x in a box mesh,
// along alpha and along r in a multi-grid
static void TestThinCells(int dir, bool multigrid)
{
	const double width = 1e-5;
	// the first two cells outside the split radius are 1 and 3 wide, all others 2
	const double thinR[9] = {0, 2, 4, 6, 7, 10, 12, 14, 16};
	const bool alongR = multigrid && (dir==0);
	ContinuousStructure csx;
	csx.SetCoordInputType(multigrid ? CYLINDRICAL : CARTESIAN);
	for (int n=0; n<3; ++n)
		for (int i=0; i<9; ++i)
		{
			const double line = (n!=dir) ? 0.1*i : width*(alongR ? thinR[i] : std::max(0, 2*i-1));
			csx.GetGrid()->AddDiscLine(n, line + 10*(n==0));
		}
	Excitation exc;
	exc.SetupDiracPulse(1e7);
	const double split = 10 + (alongR ? 6.5*width : 0.35);
	std::unique_ptr<Operator> op(multigrid ? Operator_CylinderMultiGrid::New({split}) : Operator::New());
	op->SetExcitationSignal(&exc);
	op->SetEngineType(Engine_Types::BASIC);
	op->SetGeometryCSX(&csx);
	int bc[6] = {0, 0, 0, 0, 0, 0};
	op->SetBoundaryCondition(bc);
	op->CalcECOperator();
	const double thinnest = (dir==1 ? 10.3 : 1)*width*std::sqrt(4/(alongR ? 3/1.5 + 1/2.0 : 3 + 1/1.5));
	check(op->GetTimestep()/(thinnest/C0), 1, "timestep of cells that are thin along " + std::to_string(dir));
}

// The currents that the extensions report, with phase = 0.05 and a timestep of 1 ns, against the
// formulas for poles and lumped elements at omega = 1e8/s: the sum of the magnitudes. What resonates
// above that has the current 10 % below its resonance, or at 1e9/s if this is lower, over the ratio of
// the frequencies.
static void TestEdgeCurrents()
{
	typedef std::complex<double> cplx;
	const double dT = 1e-9, phase = 0.05;
	const cplx jw(0, 2*phase/dT);
	ContinuousStructure csx;
	for (int n=0; n<3; ++n)
		for (int i=0; i<16; ++i)
			csx.GetGrid()->AddDiscLine(n, i+0.05*i*i);
	CSRectGrid* grid = csx.GetGrid();
	auto addBox = [&csx, grid](CSProperties* prop, int x0, int x1, int y1, int z1) {
		csx.AddProperty(prop);
		CSPrimBox* box = new CSPrimBox(csx.GetParameterSet(), prop);
		const double coords[6] = {grid->GetLine(0, x0), grid->GetLine(0, x1), 0, grid->GetLine(1, y1),
		                          0, grid->GetLine(2, z1)};
		for (int n=0; n<6; ++n)
			box->SetCoord(n, coords[n]);
	};

	// other materials first in the lists of the poles, on planes across x: one with only the pole 0,
	// one with only the pole 2, on more nodes, and one with a Debye pole
	for (int i=0; i<2; ++i)
	{
		CSPropLorentzMaterial* other = new CSPropLorentzMaterial(csx.GetParameterSet());
		other->SetDispersionOrder(1+2*i);
		other->SetEpsPlasmaFreq(2*i, 1e7);
		other->SetEpsRelaxTime(2*i, 1e-8);
		other->SetEpsLorPoleFreq(2*i, i*2e7);
		addBox(other, 2*i, 3*i, 11, 11);
	}
	CSPropDebyeMaterial* otherDebye = new CSPropDebyeMaterial(csx.GetParameterSet());
	otherDebye->SetDispersionOrder(1);
	otherDebye->SetEpsDelta(0, 1);
	otherDebye->SetEpsRelaxTime(0, 1e-8);
	addBox(otherDebye, 1, 1, 11, 11);

	// a Drude pole with losses, a magnetic pole and a Lorentz pole without losses, which resonates at
	// 1.9e8/s, and two Debye poles; along z with other values, there the Lorentz pole resonates at
	// 6.3e7/s
	const double plasma[3] = {2e7, 0, 3e7}, relax = 2e-8, delta[2] = {3, 7}, tau[2] = {5e-9, 2e-8};
	const double pole[3] = {3e7, 3e7, 1e7}, factor[3] = {1, 1, 0.7};
	CSPropLorentzMaterial* lorentz = new CSPropLorentzMaterial(csx.GetParameterSet());
	CSPropDebyeMaterial* debye = new CSPropDebyeMaterial(csx.GetParameterSet());
	lorentz->SetDispersionOrder(3);
	debye->SetDispersionOrder(2);
	lorentz->SetIsotropy(false);
	debye->SetIsotropy(false);
	for (int n=0; n<3; ++n)
	{
		lorentz->SetEpsilon(2, n);
		lorentz->SetEpsPlasmaFreq(0, plasma[0]*factor[n], n);
		lorentz->SetEpsRelaxTime(0, relax*factor[n], n);
		lorentz->SetMuePlasmaFreq(1, 1e7, n);
		lorentz->SetEpsPlasmaFreq(2, plasma[2]*factor[n], n);
		lorentz->SetEpsLorPoleFreq(2, pole[n], n);
		for (int o=0; o<2; ++o)
		{
			debye->SetEpsDelta(o, delta[o]*factor[n], n);
			debye->SetEpsRelaxTime(o, tau[o]*factor[n], n);
		}
	}
	addBox(lorentz, 4, 5, 11, 11);
	addBox(debye, 6, 7, 11, 11);
	// an inductor with a parallel resistor, whose current is in the coefficients, and series circuits,
	// with a larger and with a smaller resistance than the cell has in a timestep. They resonate at w0
	// and count at omega: two are damped too much for their resonance, and three resonate right at
	// 1e8/s, the last one just far enough below it
	const double R[8] = {300, 440, 0.1, 600, 600, 5, 5, 5};
	const double L[8] = {1e-7, 1e-6, 2.5e-10, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6};
	const double w0[8] = {0, 5e8, 2e9, 5e8, 1.5e8, 1.05e8, 0.9e8, 0.88e8};
	const double omega[8] = {1e8, 0.9*5e8, 1e9, 1e8, 1e8, 0.9*1.05e8, 0.9*0.9e8, 1e8};
	for (int i=0; i<8; ++i)
	{
		CSPropLumpedElement* element = new CSPropLumpedElement(csx.GetParameterSet());
		element->SetDirection(2);
		element->SetCaps(false);
		element->SetLEtype(i ? CSPropLumpedElement::SERIES : CSPropLumpedElement::PARALLEL);
		element->SetResistance(R[i]);
		element->SetInductance(L[i]);
		if (i)
			element->SetCapacity(1/(w0[i]*w0[i]*L[i]));
		addBox(element, 8+i, 8+i, 1, 2);
	}
	Excitation exc;
	exc.SetupDiracPulse(1e7);
	std::unique_ptr<Operator> op(Operator::New());
	op->SetExcitationSignal(&exc);
	op->SetEngineType(Engine_Types::BASIC);
	op->SetTimestep(dT);
	op->AddExtension(new Operator_Ext_LumpedRLC(op.get()));
	op->AddExtension(new Operator_Ext_LorentzMaterial(op.get()));
	op->AddExtension(new Operator_Ext_DebyeMaterial(op.get()));
	op->SetGeometryCSX(&csx);
	int bc[6] = {-1, -1, -1, -1, -1, -1};
	op->SetBoundaryCondition(bc);
	op->CalcECOperator();

	auto checkEdge = [&op, phase](int n, unsigned int x, unsigned int yz, double expected, const std::string& what) {
		const unsigned int pos[3] = {x, yz, yz};
		double current = 0;
		for (size_t e=0; e<op->GetNumberOfExtentions(); ++e)
			current += op->GetExtension(e)->GetEdgeCurrent(n, pos, phase);
		current /= op->GetVI(n, x, yz, yz);
		check(current/(expected>0 ? expected : 1), expected>0, "current of " + what + " along " + std::to_string(n));
	};
	for (int n=0; n<3; ++n)
	{
		double chi = 0, chiDebye = 0;
		for (int o=0; o<3; o+=2)
		{
			const double w = 2*PI*plasma[o]*factor[n], wPole = 2*PI*pole[n];
			chi += w*w/std::abs(o==0 ? jw*jw + jw/(relax*factor[n])
			                         : n==2 ? wPole*wPole + jw*jw : wPole*wPole*(1-0.9*0.9));
		}
		for (int o=0; o<2; ++o)
			chiDebye += delta[o]*factor[n]/std::abs(1.0 + jw*tau[o]*factor[n]);
		const unsigned int inDebye[3] = {6, 2, 2};
		const double w = std::abs(jw);
		checkEdge(n, 4, 2, w*chi*(dT/op->GetVI(n, 4, 2, 2)), "the Lorentz poles");   // VI is dT over C
		checkEdge(n, 6, 2, w*EPS0*chiDebye*op->GetEdgeArea(n, inDebye)/op->GetEdgeLength(n, inDebye),
		          "the Debye poles");
		for (int i=0; i<8; ++i)   // two edges in series and two in parallel: the impedance of each is that of all
		{
			const cplx Z(i ? R[i] : 0, omega[i]*L[i]*(1 - std::pow(w0[i]/omega[i], 2)));
			checkEdge(n, 8+i, 0, (n==2) ? w/omega[i]/std::abs(Z) : 0, "element " + std::to_string(i));
		}
	}
}

int main()
{
	TestCoupling(Engine_Types::BASIC, false, true, true);   // the full circle has no side walls
	TestCoupling(Engine_Types::BASIC, true, true, false);
	TestCoupling(Engine_Types::BASIC, true, false, true);
	TestCoupling(Engine_Types::SSE, false, false, false, CONDUCTORS);
	TestCoupling(Engine_Types::BASIC, false, false, false, CONDUCTORS, 0);
	TestCoupling(Engine_Types::BASIC, false, false, false, POLES);
	TestCoupling(Engine_Types::BASIC, true, false, false, POLES);
	TestTimestep();
	TestThinCells(0, false);
	TestThinCells(1, true);
	TestThinCells(0, true);
	TestEdgeCurrents();
	if (failures==0)
		std::cout << "all multi-grid coupling tests passed" << std::endl;
	return failures!=0;
}
