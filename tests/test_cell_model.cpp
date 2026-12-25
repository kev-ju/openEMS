/*
*	Copyright (C) 2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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
  Tests for CellModel_NodeSet, the lookup of the cell model from a mesh node
  to its index in an extension's cell list (the coefficients of a dispersive
  cell): for nodes added in ascending order, Find() must give each its index
  and -1 for every other node. The sets cover the word boundaries of the bit
  set (nodes 0, 63, 64, the last), empty and full words, and a sparse random
  set over many words.

  And for the runs of CellModel, on operators with coefficients set by hand: one of
  them varies along a line, by less and by more than the cells of a run may differ.
  The coefficients that the model has for each cell, and the mean run lengths that
  the fast axis is chosen by, follow by hand. And which runs of a PML are merged.

  Run through ctest, see test_engine_plan.cpp. Exits non-zero and prints
  "FAIL: ..." per failed check.
*/

#include "FDTD/cell_model.h"
#include "FDTD/excitation.h"
#include "FDTD/extensions/operator_ext_debyematerial.h"
#include "FDTD/extensions/operator_ext_lorentzmaterial.h"
#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/operator.h"
#include "tools/global.h"

#include "ContinuousStructure.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int g_failures = 0;

static void Check(const std::string& name, size_t nodes, const std::vector<size_t>& members)
{
	CellModel_NodeSet set;
	set.Init(nodes);
	for (size_t lin : members)
		if (!set.Add(lin))
		{
			std::cerr << "FAIL: " << name << ": node " << lin << " added twice" << std::endl;
			++g_failures;
			return;
		}
	if (!members.empty() && set.Add(members.front()))
	{
		std::cerr << "FAIL: " << name << ": a node in the set added again" << std::endl;
		++g_failures;
	}
	set.Finish();
	std::vector<int64_t> expect(nodes, -1);
	for (size_t i=0; i<members.size(); ++i)
		expect[members[i]] = (int64_t)i;
	for (size_t lin=0; lin<nodes; ++lin)
		if (set.Find(lin)!=expect[lin])
		{
			std::cerr << "FAIL: " << name << ": Find(" << lin << ") = " << set.Find(lin) << ", expected " << expect[lin] << std::endl;
			++g_failures;
			return;
		}
}

// The coefficients of a cell: of the main update, a UPML, the Drude/Lorentz and the Debye poles
static const int POLES = 4;   // of each kind
enum Coeff {NONE=-1, M, VV, UVV, UFO, UFN, K_INT, K_EXT=K_INT+POLES, K_LOR=K_EXT+POLES,
            RELAX=K_LOR+POLES, DRIVE=RELAX+POLES, LAST_DRIVE=DRIVE+POLES-1};

// The coefficient under test along a line, in steps of 2^-23 from 1. The cells of a run may differ from its first by
// 4 steps; the model has the first, rounded to 8.
static const int STEPS[7] = {0, -4, 4, 5, 9, 13, 3}, ROUNDED[7] = {0, 0, 0, 8, 8, 16, 0};

// An operator with one coefficient that varies along an axis by STEPS.
// With NONE all coefficients are 0: metal, with a UPML in the second half of each line.
struct Case
{
	int coeff, axis;
	unsigned int num[3];   // mesh lines
	bool upml, disp, rounded;

	Case(int c) : coeff(c), axis((c+1)%3)
	{
		num[axis] = (c==NONE) ? 29 : 8;
		num[(axis+1)%3] = 5;
		num[(axis+2)%3] = 10;
		upml = (c==NONE) || ((c>=UVV) && (c<K_INT));
		disp = c>=K_INT;
		rounded = (c==M) || ((c>=K_EXT) && (c<RELAX)) || (c>=DRIVE);   // the others have to be equal in a run
	}
	size_t Nodes() const {return (size_t)num[0]*num[1]*num[2];}
	unsigned int StartUPML() const {return (coeff==NONE) ? num[axis]/2 : 0;}
	bool Varies(int f) const {return (coeff!=NONE) && ((coeff<RELAX) || (f==0));}   // Debye poles: only in the voltages
	// the runs of a line along the axis
	unsigned int Runs(int f) const {return (coeff==NONE) ? 2 : (Varies(f) ? (rounded ? 4 : 7) : 1);}

	// vv is 1, every other coefficient has a power of 2 of its own per field and component, the one under test -2
	// times that on every second line of the next axis
	double Value(int c, int f, int n, const unsigned int* pos, const int* steps=STEPS) const
	{
		const double base = (coeff==NONE) ? 0 : ((c==VV) ? 1 : std::ldexp(1.0, c-DRIVE-6+32*f+10*n));
		return (c==coeff) ? base*((pos[(axis+1)%3]%2) ? -2 : 1)*(1+std::ldexp(steps[std::min(pos[axis], 6u)], -23)) : base;
	}
	// what the model should have for a cell: class, m, vv, uvv, ufo, ufn, share and the poles
	std::vector<double> Cell(int f, int n, const unsigned int* pos) const
	{
		auto value = [&](int c) {return Value(c, f, n, pos, rounded ? ROUNDED : STEPS);};
		int cls = (value(VV)==0) ? CellModel_Set::ZERO : ((value(VV)==1) ? CellModel_Set::LOSSLESS : CellModel_Set::LOSSY);
		if (disp)
			cls = CellModel_Set::DISP;
		if (upml && (pos[axis]>=StartUPML()))
			cls = (coeff==NONE) ? CellModel_Set::UPML : CellModel_Set::UPML_PROFILE;   // short runs are merged
		std::vector<double> cell = {(double)cls, value(M), value(VV), 0, 0, 0, 0};
		for (int c=UVV; c<K_INT && upml; ++c)
			cell[1+c] = value(c);
		for (int p=0; p<POLES && disp; ++p)
			cell.insert(cell.end(), {value(K_INT+p), value(K_EXT+p), (p+1<POLES) ? value(K_LOR+p) : 0});
		double S = 0;
		for (int p=0; p<POLES && disp && (f==0); ++p)
		{
			cell.insert(cell.end(), {value(RELAX+p), value(DRIVE+p), 0});
			S += value(DRIVE+p);
		}
		cell[6] = (float)(S/(1+S));
		return cell;
	}
	template <class Fn> void ForEachNode(Fn fn) const
	{
		unsigned int pos[3];
		size_t i = 0;
		for (pos[0]=0; pos[0]<num[0]; ++pos[0])
			for (pos[1]=0; pos[1]<num[1]; ++pos[1])
				for (pos[2]=0; pos[2]<num[2]; ++pos[2])
					fn(pos, i++);
	}
	// an array [order][component][node] of a dispersive extension
	template <class T, class Fn> T*** Array(int order, Fn value) const
	{
		T*** a = new T**[order];
		for (int o=0; o<order; ++o)
		{
			a[o] = new T*[3];
			for (int n=0; n<3; ++n)
			{
				a[o][n] = new T[Nodes()];
				ForEachNode([&](const unsigned int* pos, size_t i) {a[o][n][i] = value(o, n, pos);});
			}
		}
		return a;
	}
	float*** Poles(int c, int f, int order=POLES) const
	{
		return Array<float>(order, [=](int o, int n, const unsigned int* pos) {return Value(c+o, f, n, pos);});
	}
	unsigned int*** Positions(int order) const
	{
		return Array<unsigned int>(order, [](int, int n, const unsigned int* pos) {return pos[n];});
	}
};

// An operator on mesh lines at a distance of 1: all geometry factors are 1, m is the coefficient of the curl
struct TestOperator
{
	ContinuousStructure csx;
	Excitation exc;
	std::unique_ptr<Operator> op;

	explicit TestOperator(const unsigned int num[3]) : op(Operator::New())
	{
		csx.GetGrid()->SetDeltaUnit(1);
		for (int n=0; n<3; ++n)
			for (unsigned int i=0; i<num[n]; ++i)
				csx.GetGrid()->AddDiscLine(n, i);
		exc.SetupDiracPulse(1e6);
		op->SetExcitationSignal(&exc);
		op->SetEngineType(Engine_Types::CPU);
		op->SetGeometryCSX(&csx);
		op->CalcECOperator();
	}
};

// the extensions with the coefficients of a case, the UPML on the lines first to last of its axis
struct TestUPML : public Operator_Ext_UPML
{
	TestUPML(Operator* op, const Case& t, unsigned int first, unsigned int last) : Operator_Ext_UPML(op)
	{
		unsigned int start[3] = {0, 0, 0}, num[3] = {t.num[0], t.num[1], t.num[2]}, stop[3] = {num[0]-1, num[1]-1, num[2]-1};
		start[t.axis] = first;
		stop[t.axis] = last;
		SetRange(start, stop);
		ArrayLib::ArrayNIJK<FDTD_FLOAT>* arrays[6] = {&vv, &vvfo, &vvfn, &ii, &iifo, &iifn};
		for (int k=0; k<6; ++k)
		{
			arrays[k]->Init("upml", num);
			t.ForEachNode([&](const unsigned int* pos, size_t) {
				for (int n=0; n<3; ++n)
					(*arrays[k])(n, pos[0], pos[1], pos[2]) = t.Value(UVV+k%3, k/3, n, pos);
			});
		}
	}
};

struct TestLorentz : public Operator_Ext_LorentzMaterial
{
	TestLorentz(Operator* op, const Case& t) : Operator_Ext_LorentzMaterial(op)
	{
		m_Order = POLES;
		m_LM_Count.assign(POLES, t.Nodes());
		m_LM_pos = t.Positions(POLES);
		m_volt_ADE_On = new bool[POLES]{true, true, true, true};
		m_curr_ADE_On = new bool[POLES]{true, true, true, true};
		m_volt_Lor_ADE_On = new bool[POLES]{true, true, true, false};   // the last one is a Drude pole
		m_curr_Lor_ADE_On = new bool[POLES]{true, true, true, false};
		v_int_ADE = t.Poles(K_INT, 0);
		i_int_ADE = t.Poles(K_INT, 1);
		v_ext_ADE = t.Poles(K_EXT, 0);
		i_ext_ADE = t.Poles(K_EXT, 1);
		v_Lor_ADE = t.Poles(K_LOR, 0, POLES-1);
		i_Lor_ADE = t.Poles(K_LOR, 1, POLES-1);
	}
};

struct TestDebye : public Operator_Ext_DebyeMaterial
{
	TestDebye(Operator* op, const Case& t) : Operator_Ext_DebyeMaterial(op)
	{
		m_Order = 1;
		m_PoleCount = POLES;
		m_LM_Count.assign(1, t.Nodes());
		m_LM_pos = t.Positions(1);
		m_volt_ADE_On = new bool[1]{true};
		m_curr_ADE_On = new bool[1]{false};
		v_relax_ADE = t.Poles(RELAX, 0);
		v_drive_ADE = t.Poles(DRIVE, 0);
	}
};

struct TestModel : public CellModel
{
	using CellModel::CellModel;
	// the component (f, n) as on a machine with 12 threads or more: from two parts, the first with one line along S
	const CellModel_Component& BuildInParts(int f, int n, int F, int S, int M)
	{
		m_MergeBesideLong = true;
		m_F = F;
		m_S = S;
		m_M = M;
		LineRuns where;
		where.chunk.resize((size_t)numLines[S]*numLines[M]);
		where.first.resize(where.chunk.size());
		where.count.resize(where.chunk.size());
		std::vector<BuildPart> parts(2);
		for (uint32_t k=0; k<2; ++k)
			BuildLines(f, n, S, M, k, k, k ? numLines[S] : 1, parts[k], where);
		size_t count[6] = {};
		MergeParts(f, n, parts, where, count);
		return Component(f, n);
	}
	// what the cells of a Case cannot show: a difference that a float does not hold, other poles or another class
	// where all else is equal, and the sets of profiles far beyond the 2^24 a float can count to
	static void TestKeys()
	{
		const double limit = std::ldexp(1.0, -21), tiny = std::ldexp(1.0, -40);
		CellKey first = CellKey();
		first.m = 1 + tiny;
		CellKey at = first, above = first, lorentz = first, debye = first, upml = first;
		at.m += limit;
		above.m = at.m + tiny;
		lorentz.nl = debye.nd = 1;
		upml.cls = CellModel_Set::UPML;
		SetKey profile(CellModel_Set::UPML_PROFILE, 0, 0xfffffffeu, 0, 0, 0, std::vector<float>()), next = profile;
		std::get<2>(next) = 0xffffffffu;
		bool ok = at.Joins(first) && (profile!=next);
		for (const CellKey& other : {above, lorentz, debye, upml})
			ok = ok && !other.Joins(first) && !first.Joins(other);
		if (ok)
			return;
		std::cerr << "FAIL: keys: the wrong cells join a run, or two profiles a set" << std::endl;
		++g_failures;
	}
};

static void TestRuns(const Case& t)
{
	auto check = [&](bool ok, const std::string& what) {
		if (ok)
			return;
		std::cerr << "FAIL: coefficient " << t.coeff << " along " << "xyz"[t.axis] << ": " << what << std::endl;
		++g_failures;
	};
	TestOperator mesh(t.num);
	std::unique_ptr<Operator>& op = mesh.op;
	t.ForEachNode([&](const unsigned int* p, size_t) {
		for (int n=0; n<3; ++n)
		{
			op->SetVV(n, p[0], p[1], p[2], t.Value(VV, 0, n, p));
			op->SetVI(n, p[0], p[1], p[2], t.Value(M, 0, n, p));
			op->SetII(n, p[0], p[1], p[2], t.Value(VV, 1, n, p));
			op->SetIV(n, p[0], p[1], p[2], t.Value(M, 1, n, p));
		}
	});
	if (t.upml)
		op->AddExtension(new TestUPML(op.get(), t, t.StartUPML(), t.num[t.axis]-1));
	if (t.disp)
	{
		op->AddExtension(new TestLorentz(op.get(), t));
		op->AddExtension(new TestDebye(op.get(), t));
	}
	TestModel model(op.get());
	model.Analyse(false);

	const int F = t.axis, S = (F+1)%3, T = (F+2)%3;
	double mean[3];
	mean[F] = 2.0*t.num[F]/(t.Runs(0) + t.Runs(1));
	mean[S] = 2.0*t.num[S]/((t.Varies(0) ? t.num[S] : 1) + (t.Varies(1) ? t.num[S] : 1));
	mean[T] = t.num[T];
	std::ostringstream text, expected;
	expected << "mean run length along x, y, z: " << mean[0] << ", " << mean[1] << ", " << mean[2] << ";";
	std::streambuf* out = std::cout.rdbuf(text.rdbuf());
	g_settings.SetVerboseLevel(1);
	model.RecommendFastAxis();
	g_settings.SetVerboseLevel(0);
	std::cout.rdbuf(out);
	check(text.str().find(expected.str())!=std::string::npos, text.str() + "expected " + expected.str());

	for (int f=0; f<2; ++f)
		for (int n=0; n<3; ++n)
		{
			const CellModel_Component& comp = model.BuildInParts(f, n, F, S, T);
			const size_t cells = (size_t)(t.num[F]-f)*(t.num[S]-f)*(t.num[T]-f);   // the currents end a line earlier
			size_t right = 0;
			unsigned int pos[3];
			for (pos[S]=0; pos[S]<t.num[S]; ++pos[S])
				for (pos[T]=0; pos[T]<t.num[T]; ++pos[T])
					for (uint64_t i=comp.first[pos[S]*t.num[T]+pos[T]]; i<comp.first[pos[S]*t.num[T]+pos[T]+1]; ++i)
					{
						const CellModel_Run& run = comp.runs[i];
						const CellModel_Set& set = comp.sets[run.set];
						for (pos[F]=run.start; pos[F]<run.stop; ++pos[F])
						{
							std::vector<double> cell = {(double)set.cls, set.m, set.vv, set.uvv, set.ufo, set.ufn, set.share};
							for (int q=0; q<5 && set.cls==CellModel_Set::UPML_PROFILE; ++q)
								cell[1+q] = comp.profile[q][set.offset+pos[F]-run.start];
							for (int p=0; p<set.nl+set.nd; ++p)
							{
								const CellModel_Pole& pole = comp.poles[set.offset+p];
								cell.insert(cell.end(), {pole.k_int, pole.k_ext, pole.k_lor});
							}
							right += cell==t.Cell(f, n, pos);
						}
					}
			// a set per value, on the odd lines another one; the profiles have one each, too
			const size_t sets = t.Varies(f) ? 2*((t.rounded ? 3 : 7) + (t.upml ? 1 : 0)) : t.Runs(f);
			check((right==cells) && (comp.sets.size()==sets), std::string(f ? "current " : "voltage ") + "xyz"[n] + ": "
			      + std::to_string(right) + " of " + std::to_string(cells) + " cells right, " + std::to_string(comp.sets.size())
			      + " sets, expected " + std::to_string(sets));
		}
}

// Which runs of a PML the cpu engine merges: the ones shorter than 4 cells, or all if they are so on average. On lines
// along x, each run with a coefficient of its own: 2 dispersive cells, a PML with 4 cells per run, one metal cell and a
// PML with 3 cells per run.
static void TestMerging()
{
	Case t(NONE);
	std::vector<double> coeff;   // per cell
	for (int length : {2, 1, 3, 2, 16, 4, 1, 1, 1, 5, 1, 1})
		coeff.insert(coeff.end(), length, 1 + coeff.size());
	t.num[0] = coeff.size();
	TestOperator mesh(t.num);
	std::unique_ptr<Operator>& op = mesh.op;
	t.ForEachNode([&](const unsigned int* pos, size_t) {
		for (int n=0; n<3; ++n)
		{
			op->SetVV(n, pos[0], pos[1], pos[2], 0);
			op->SetVI(n, pos[0], pos[1], pos[2], 0);
		}
		op->SetIV(0, pos[0], pos[1], pos[2], coeff[pos[0]]);
	});
	op->AddExtension(new TestUPML(op.get(), t, 2, 29));
	op->AddExtension(new TestUPML(op.get(), t, 31, t.num[0]-1));
	Case dispersive(t);
	dispersive.coeff = LAST_DRIVE;
	dispersive.num[0] = 2;
	op->AddExtension(new TestLorentz(op.get(), dispersive));
	TestModel model(op.get());
	model.Analyse(true);

	// the lengths of the runs of Hx on a line at the wall, and on one inside: there the metal cell is in no run
	const CellModel_Component& comp = model.BuildInParts(1, 0, 0, 1, 2);
	std::string lengths;
	for (size_t line : {(size_t)0, (size_t)t.num[2]+1})
		for (uint64_t i=comp.first[line]; i<comp.first[line+1]; ++i)
			lengths += std::to_string(comp.runs[i].stop - comp.runs[i].start) + " ";
	const std::string expected = "2 6 16 4 2 1 6 2 6 16 4 2 6 ";
	if (lengths==expected)
		return;
	std::cerr << "FAIL: merging: runs of " << lengths << "cells, expected " << expected << std::endl;
	++g_failures;
}

int main()
{
	Check("edges", 200, {0, 63, 64, 127, 128, 199});
	std::vector<size_t> full;
	for (size_t lin=64; lin<192; ++lin)
		full.push_back(lin);
	Check("full words", 256, full);
	Check("empty", 100, {});
	Check("one node", 1, {0});
	std::mt19937 rng(1);
	std::vector<size_t> sparse;
	for (size_t lin=0; lin<100000; ++lin)
		if (rng()%7==0)
			sparse.push_back(lin);
	Check("sparse", 100000, sparse);
	TestModel::TestKeys();
	TestMerging();
	for (int c : {NONE, M, VV, UVV, UFO, UFN, K_LOR, RELAX, LAST_DRIVE})
		TestRuns(Case(c));
	if (g_failures==0)
		std::cout << "test_cell_model: all checks passed" << std::endl;
	return g_failures ? 1 : 0;
}
