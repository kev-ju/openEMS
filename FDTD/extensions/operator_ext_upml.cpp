/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "operator_ext_upml.h"
#include "FDTD/operator_cylindermultigrid.h"
#include "engine_ext_upml.h"
#include "fparser.hh"
#include "operator_ext_debyematerial.h"
#include "CSPropDebyeMaterial.h"
#include <complex>

using namespace std;

Operator_Ext_UPML::Operator_Ext_UPML(Operator* op, Operator_Ext_UPML* previous) : Operator_Extension(op)
{
	m_First = previous ? previous->m_First : this;
	setlocale(LC_NUMERIC, "en_US.UTF-8");
	//default grading function
	SetGradingFunction(" -log(1e-6)*log(2.5)/(2*dl*Z*(pow(2.5,W/dl)-1)) * pow(2.5, D/dl) ");

	for (int n=0; n<6; ++n)
	{
		m_BC[n]=0;
		m_Size[n]=0;
	}
	for (int n=0; n<3; ++n)
	{
		m_StartPos[n]=0;
		m_numLines[n]=0;
	}
}

Operator_Ext_UPML::~Operator_Ext_UPML()
{
	DeleteOp();
}

void Operator_Ext_UPML::SetBoundaryCondition(const int* BCs, const unsigned int size[6])
{
	for (int n=0; n<6; ++n)
	{
		m_BC[n]=BCs[n];
		m_Size[n]=size[n];
	}
}

void Operator_Ext_UPML::SetRange(const unsigned int start[3], const unsigned int stop[3])
{
	for (int n=0; n<3; ++n)
	{
		m_StartPos[n]=start[n];
		m_numLines[n]=stop[n]-start[n]+1;
	}
}

// whether a node of the box from start to stop (inclusive) belongs to this pml
bool Operator_Ext_UPML::Overlaps(const unsigned int start[3], const unsigned int stop[3]) const
{
	bool overlap = true;
	for (int n=0; n<3; ++n)
		overlap = overlap && (start[n]<m_StartPos[n]+m_numLines[n]) && (stop[n]>=m_StartPos[n]);
	return overlap;
}

bool Operator_Ext_UPML::Create_UPML(Operator* op, const int ui_BC[6], const unsigned int ui_size[6], string gradFunc)
{
	int BC[6]={ui_BC[0],ui_BC[1],ui_BC[2],ui_BC[3],ui_BC[4],ui_BC[5]};
	unsigned int size[6]={ui_size[0],ui_size[1],ui_size[2],ui_size[3],ui_size[4],ui_size[5]};

	//check if mesh is large enough to support the pml
	for (int n=0; n<3; ++n)
		if ( ((size[2*n]+1)*(BC[2*n]==3)+(size[2*n+1]+1)*(BC[2*n+1]==3)) >= op->GetNumberOfLines(n,true) )
		{
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: Not enough lines in direction: " << n << ", resetting to PEC" << endl;
			BC[2*n]=0;
			size[2*n]=0;
			BC[2*n+1]=0;
			size[2*n+1]=0;
		}

	//check cylindrical coord compatiblility
	Operator_Cylinder* op_cyl = dynamic_cast<Operator_Cylinder*>(op);
	if (op_cyl)
	{
		if ((BC[0]==3) && (op_cyl->GetClosedAlpha() || op_cyl->GetR0Included()))
		{
			BC[0]=0;
			size[0]=0;
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: An upml in r-min direction is not possible, resetting to PEC..." << endl;
		}
		if ( (BC[2]==3) && (op_cyl->GetClosedAlpha()) )
		{
			BC[2]=0;
			size[2]=0;
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: An upml in alpha-min direction is not possible, resetting to PEC..." << endl;
		}
		if ( (BC[3]==3) && (op_cyl->GetClosedAlpha()) )
		{
			BC[3]=0;
			size[3]=0;
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: An upml in alpha-max direction is not possible, resetting to PEC..." << endl;
		}
	}

	//check cylindrical coord compatiblility
	if (dynamic_cast<Operator_CylinderMultiGrid*>(op))
	{
		if (BC[2]==3)
		{
			BC[2]=0;
			size[2]=0;
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: An upml in alpha direction is not possible for a cylindrical multi-grid, resetting to PEC..." << endl;
		}
		if (BC[3]==3)
		{
			BC[3]=0;
			size[3]=0;
			cerr << "Operator_Ext_UPML::Create_UPML: Warning: An upml in alpha direction is not possible for a cylindrical multi-grid, resetting to PEC..." << endl;
		}
	}


	Operator_Ext_UPML* op_ext_upml=NULL;
	unsigned int start[3]={0 ,0 ,0};
	unsigned int stop[3] ={op->GetNumberOfLines(0,true)-1,op->GetNumberOfLines(1,true)-1,op->GetNumberOfLines(2,true)-1};

	//create a pml in x-direction over the full width of yz-space
	if (BC[0]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[0]=0;
		stop[0] =size[0];
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}
	if (BC[1]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[0]=op->GetNumberOfLines(0,true)-1-size[1];
		stop[0] =op->GetNumberOfLines(0,true)-1;
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}

	//create a pml in y-direction over the xz-space (if a pml in x-direction already exists, skip that corner regions)
	start[0]=(size[0]+1)*(BC[0]==3);
	stop[0] =op->GetNumberOfLines(0,true)-1-(size[1]+1)*(BC[1]==3);

	if (BC[2]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[1]=0;
		stop[1] =size[2];
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}
	if (BC[3]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[1]=op->GetNumberOfLines(1,true)-1-size[3];
		stop[1] =op->GetNumberOfLines(1,true)-1;
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}

	//create a pml in z-direction over the xy-space (if a pml in x- and/or y-direction already exists, skip that corner/edge regions)
	start[1]=(size[2]+1)*(BC[2]==3);
	stop[1] =op->GetNumberOfLines(1,true)-1-(size[3]+1)*(BC[3]==3);

	//exclude x-lines that does not belong to the base multi-grid operator;
	Operator_CylinderMultiGrid* op_cyl_MG = dynamic_cast<Operator_CylinderMultiGrid*>(op);
	if (op_cyl_MG)
		start[0] = op_cyl_MG->GetSplitPos()-1;

	if (BC[4]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[2]=0;
		stop[2] =size[4];
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}
	if (BC[5]==3)
	{
		op_ext_upml = new Operator_Ext_UPML(op, op_ext_upml);
		op_ext_upml->SetGradingFunction(gradFunc);
		start[2]=op->GetNumberOfLines(2,true)-1-size[5];
		stop[2] =op->GetNumberOfLines(2,true)-1;
		op_ext_upml->SetBoundaryCondition(BC, size);
		op_ext_upml->SetRange(start,stop);
		op->AddExtension(op_ext_upml);
	}

	BC[1]=0;
	size[1]=0;
	//create pml extensions (in z-direction only) for child operators in cylindrical multigrid operators
	while (op_cyl_MG)
	{
		Operator_Cylinder* op_child = op_cyl_MG->GetInnerOperator();
		op_cyl_MG = dynamic_cast<Operator_CylinderMultiGrid*>(op_child);
		for (int n=0; n<2; ++n)
		{
			start[n]=0;
			stop[n]=op_child->GetNumberOfLines(n,true)-1;
		}

		if (op_cyl_MG)
			start[0] = op_cyl_MG->GetSplitPos()-1;

		if (BC[4]==3)
		{
			op_ext_upml = new Operator_Ext_UPML(op_child, op_ext_upml);
			op_ext_upml->SetGradingFunction(gradFunc);
			start[2]=0;
			stop[2] =size[4];
			op_ext_upml->SetBoundaryCondition(BC, size);
			op_ext_upml->SetRange(start,stop);
			op_child->AddExtension(op_ext_upml);
		}
		if (BC[5]==3)
		{
			op_ext_upml = new Operator_Ext_UPML(op_child, op_ext_upml);
			op_ext_upml->SetGradingFunction(gradFunc);
			start[2]=op->GetNumberOfLines(2,true)-1-size[5];
			stop[2] =op->GetNumberOfLines(2,true)-1;
			op_ext_upml->SetBoundaryCondition(BC, size);
			op_ext_upml->SetRange(start,stop);
			op_child->AddExtension(op_ext_upml);
		}
	}

	return true;
}


void Operator_Ext_UPML::DeleteOp()
{
}


bool Operator_Ext_UPML::SetGradingFunction(string func)
{
	if (func.empty())
		return true;

	m_GradFunc = func;
	// only checked here: the build parses it per thread (CalcGradingKappa())
	FunctionParser grading;
	int res = grading.Parse(m_GradFunc.c_str(), "D,dl,W,Z,N");
	if (res < 0) return true;

	cerr << "Operator_Ext_UPML::SetGradingFunction: Warning, an error occurred parsing the pml grading function (see below) ..." << endl;
	cerr << func << "\n" << string(res, ' ') << "^\n" << grading.ErrorMsg() << "\n";
	return false;
}

void Operator_Ext_UPML::CalcGradingKappa(FunctionParser& grading, int ny, unsigned int pos[3], double Zm, double kappa_v[3], double kappa_i[3])
{
	double depth=0;
	double width=0;
	for (int n=0; n<3; ++n)
	{
		if ((pos[n] <= m_Size[2*n]) && (m_BC[2*n]==3))  //lower pml in n-dir
		{
			width = (m_Op->GetDiscLine(n,m_Size[2*n]) - m_Op->GetDiscLine(n,0))*m_Op->GetGridDelta();
			depth = width - (m_Op->GetDiscLine(n,pos[n]) - m_Op->GetDiscLine(n,0))*m_Op->GetGridDelta();

			if ((m_Op_Cyl) && (n==1))
			{
				width *= m_Op_Cyl->GetDiscLine(0,pos[0]);
				depth *= m_Op_Cyl->GetDiscLine(0,pos[0]);
			}

			if (n==ny)
				depth-=m_Op->GetEdgeLength(n,pos)/2;
			double vars[5] = {depth, width/m_Size[2*n], width, Zm, (double)m_Size[2*n]};
			if (depth>0)
				kappa_v[n] = grading.Eval(vars);
			else
				kappa_v[n]=0;
			if (n==ny)
				depth+=m_Op->GetEdgeLength(n,pos)/2;

			if (n!=ny)
				depth-=m_Op->GetEdgeLength(n,pos)/2;
			if (depth<0)
				depth=0;
			vars[0]=depth;
			if (depth>0)
				kappa_i[n] = grading.Eval(vars);
			else
				kappa_i[n] = 0;
		}
		else if ((pos[n] >= m_Op->GetNumberOfLines(n,true) -1 -m_Size[2*n+1]) && (m_BC[2*n+1]==3))  //upper pml in n-dir
		{
			width = (m_Op->GetDiscLine(n,m_Op->GetNumberOfLines(n,true)-1) - m_Op->GetDiscLine(n,m_Op->GetNumberOfLines(n,true)-m_Size[2*n+1]-1))*m_Op->GetGridDelta();
			depth = width - (m_Op->GetDiscLine(n,m_Op->GetNumberOfLines(n,true)-1) - m_Op->GetDiscLine(n,pos[n]))*m_Op->GetGridDelta();

			if ((m_Op_Cyl) && (n==1))
			{
				width *= m_Op_Cyl->GetDiscLine(0,pos[0]);
				depth *= m_Op_Cyl->GetDiscLine(0,pos[0]);
			}

			if (n==ny)
				depth+=m_Op->GetEdgeLength(n,pos)/2;
			double vars[5] = {depth, width/(m_Size[2*n+1]), width, Zm, (double)m_Size[2*n+1]};
			if (depth>0)
				kappa_v[n] = grading.Eval(vars);
			else
				kappa_v[n]=0;
			if (n==ny)
				depth-=m_Op->GetEdgeLength(n,pos)/2;

			if (n!=ny)
				depth+=m_Op->GetEdgeLength(n,pos)/2;
			if (depth>width)
				depth=0;
			vars[0]=depth;
			if (depth>0)
				kappa_i[n] = grading.Eval(vars);
			else
				kappa_i[n]=0;
		}
		else
		{
			kappa_v[n] = 0;
			kappa_i[n] = 0;
		}
	}
}

// The conductivities for s = 1 + kappa/(eps0*(jw+alpha)) instead of s = 1 + kappa/(eps0*jw), with
// alphaKappa = alpha*eps0. Exact for one PML. Where they overlap, the update has jw*(jw+2*alpha) in
// place of (jw+alpha)^2 in the component along the third axis: the same phase to the order alpha/w.
static void ShiftKappa(int n, double alphaKappa, double kappa[3])
{
	const int nP = (n+1)%3, nPP = (n+2)%3;
	const int others = (kappa[nP]!=0) + (kappa[nPP]!=0);
	if ((kappa[nP]!=0) || (others==0))
		kappa[nP] += alphaKappa;
	if (kappa[nPP]!=0)
		kappa[nPP] += alphaKappa;
	kappa[n] += std::max(others,1)*alphaKappa;
}

// The Debye material at an edge: eps_inf, then strength and relaxation time of each pole
static void GetDebyePoles(Operator* op, int n, unsigned int pos[3], double dT,
	const std::vector<CSPrimitives*>& prims, std::vector<double>& poles)
{
	poles.clear();
	double coord[3];
	op->GetYeeCoords(n, pos, coord, false);
	CSPropDebyeMaterial* mat = dynamic_cast<CSPropDebyeMaterial*>(
		op->GetGeometryCSX()->GetPropertyByCoordPriority(coord, prims));
	if (mat==NULL)
		return;
	poles.push_back(mat->GetEpsilonWeighted(n,coord));
	for (int o=0; o<mat->GetDispersionOrder(); ++o)
	{
		const double strength = mat->GetEpsDeltaWeighted(o,n,coord);
		const double relaxTime = mat->GetEpsRelaxTimeWeighted(o,n,coord);
		if ((strength>0) && (relaxTime>=DEBYE_MIN_TAU_PER_DT*dT))
			poles.insert(poles.end(), {strength, relaxTime});
	}
}

// The frequency shift alpha (1/s) of all PMLs. At low frequency a PML only turns the phase of an
// evanescent wave exp(-g*x). The wave can then grow in a stack of layers with losses, where the
// angle of g is up to half the loss angle d of the lossiest layer. It cannot if
//   Q*w*tan(d/2) <= w^2 + alpha^2 + Q*alpha
// at every w, with Q the mean of kappa/eps0 over the length in which the wave is caught.
double Operator_Ext_UPML::CalcFrequencyShift(double dT)
{
	ContinuousStructure* csx = m_Op->GetGeometryCSX();
	if (m_Shift.count(dT) || csx->GetPropertyByType(CSProperties::DEBYEMATERIAL).empty())
		return m_Shift[dT];
	double& shift = m_Shift[dT];   // 0

	int numLines[3], lower[3], upper[3];   // the PMLs end at lines lower and upper
	for (int a=0; a<3; ++a)
	{
		numLines[a] = m_Op->GetNumberOfLines(a,true);
		lower[a] = (m_BC[2*a]==3) ? m_Size[2*a] : 0;
		upper[a] = numLines[a]-1 - ((m_BC[2*a+1]==3) ? m_Size[2*a+1] : 0);
	}
	// an edge inside a PML of axis a; not on its first line or the outer wall, where a body may end
	auto insidePML = [&](int a, int n, int line) {
		const int middle = 2*line + (n==a);   // in half cells
		return ((middle>0) && (middle<2*lower[a])) || ((middle>2*upper[a]) && (middle<2*(numLines[a]-1)));
	};

	// Q per axis; in cylindrical coordinates the one along alpha is that at the second line in r
	double meanQ[3], largestQ[3] = {};
	FunctionParser grading;
	grading.Parse(m_GradFunc.c_str(), "D,dl,W,Z,N");
	for (int a=0; a<3; ++a)
	{
		double integral=0, thickness=0, width=0;
		unsigned int pos[3] = {1};
		for (pos[a]=0; (int)pos[a]<numLines[a]-1; ++pos[a])
		{
			const double edge = m_Op->GetEdgeLength(a,pos);
			width += edge;
			if (!insidePML(a, a, pos[a]))
				continue;
			double kappa_v[3], kappa_i[3];
			CalcGradingKappa(grading, a, pos, Z0, kappa_v, kappa_i);
			integral += kappa_v[a]/EPS0*edge;
			thickness += edge;
			largestQ[a] = std::max(largestQ[a], kappa_v[a]/EPS0);
		}
		// the mean over the whole line, at most 7/2 of the PMLs: metal may be nearer (unused without a PML)
		meanQ[a] = integral/std::min(width, 3.5*thickness);
	}

	// the Debye materials in the PMLs, each with the largest Q it needs
	typedef std::map<std::vector<double>, double> Materials;
	std::vector<Materials> found(m_Op->GetBuildThreads());
	auto add = [](Materials& materials, std::vector<double> poles, double Q) {
		// rounded: with a weight function every edge may have a material of its own
		for (double& value : poles)
			value = exp(round(1e4*log(value))/1e4);
		double& largest = materials[poles];
		largest = std::max(largest, Q);
	};
	m_Op->ParallelFor((size_t)numLines[0]*numLines[1], [&](unsigned int thread, size_t begin, size_t end) {
		std::vector<double> poles, polesBefore;
		for (size_t col=begin; col<end; ++col)
		{
			unsigned int pos[3] = {(unsigned int)(col/numLines[1]), (unsigned int)(col%numLines[1])};
			std::vector<CSPrimitives*> prims =
				m_Op->GetPrimitivesBoundBox(pos[0], pos[1], -1, CSProperties::MATERIAL);
			for (pos[2]=0; (int)pos[2]<numLines[2]; ++pos[2])
				for (int n=0; n<3; ++n)
					for (int a=0; a<3; ++a)
					{
						if (((int)pos[n]==numLines[n]-1) || !insidePML(a, n, pos[a]))
							continue;
						GetDebyePoles(m_Op, n, pos, dT, prims, poles);
						double Q = meanQ[a];
						if (insidePML(a, n, (int)pos[a]-1))
						{
							unsigned int before[3] = {pos[0], pos[1], pos[2]};
							--before[a];
							GetDebyePoles(m_Op, n, before, dT, prims, polesBefore);
							if (polesBefore!=poles)
							{
								// a body that ends inside the PML can hold waves that never leave it
								Q = largestQ[a];
								add(found[thread], polesBefore, Q);
							}
						}
						add(found[thread], poles, Q);
					}
		}
	});

	for (size_t t=0; t<found.size(); ++t)
		for (const Materials::value_type& material : found[t])
		{
			const std::vector<double>& poles = material.first;
			const double Q = material.second;
			for (double w=1e4; (w<1e14) && !poles.empty(); w*=1.05)
			{
				// an edge on the surface of a layer has the mean of two eps_inf, but the poles of the layer
				std::complex<double> eps = (poles[0] + 1)/2;
				for (size_t k=1; k<poles.size(); k+=2)
					eps += poles[k]/std::complex<double>(1, w*poles[k+1]);
				const double needed = (sqrt(std::max(0.0, Q*Q + 4*w*(Q*tan(-arg(eps)/2) - w))) - Q)/2;
				// half as much again: Q is a mean, and an overlap needs up to a fifth more
				shift = std::max(shift, 1.5*needed);
			}
		}
	if (g_settings.GetVerboseLevel()>0)
		cout << "Operator_Ext_UPML: Frequency shift: " << shift/(2*PI) << " Hz" << endl;
	return shift;
}

bool Operator_Ext_UPML::BuildExtension()
{
	/*Calculate the upml coefficients as defined in:
	  Allen Taflove, computational electrodynamics - the FDTD method, third edition, chapter 7.8, pages 297-300
	  - modified by Thorsten Liebig to match the equivalent circuit (EC) FDTD method
	  - kappa is used for conductivities (instead of sigma)
	*/
	if (m_Op==NULL)
		return false;

	vv.Init("vv", m_numLines);
	vvfo.Init("vvfo", m_numLines);
	vvfn.Init("vvfn", m_numLines);
	ii.Init("ii", m_numLines);
	iifo.Init("iifo", m_numLines);
	iifn.Init("iifn", m_numLines);

	const double dT = m_Op->GetTimestep();
	const double alphaKappa = m_First->CalcFrequencyShift(dT)*EPS0;
	// the main coefficients of the box are rewritten below
	m_Op->m_Coeffs->ReserveBox(m_StartPos, m_numLines);

	// The grading of axis a depends only on the line along a and on whether the edge is along a (in
	// Cartesian coordinates; in cylindrical ones alpha depends on r too): computed once per line, by
	// CalcGradingKappa() itself, and looked up per edge. [ny][a][line in the box]
	std::vector<double> gradV[3][3], gradI[3][3];
	if (m_Op_Cyl==NULL)
	{
		FunctionParser grading;
		grading.Parse(m_GradFunc.c_str(), "D,dl,W,Z,N");
		for (int ny=0; ny<3; ++ny)
			for (int a=0; a<3; ++a)
			{
				gradV[ny][a].resize(m_numLines[a]);
				gradI[ny][a].resize(m_numLines[a]);
				unsigned int pos[3] = {m_StartPos[0], m_StartPos[1], m_StartPos[2]};
				for (unsigned int l=0; l<m_numLines[a]; ++l)
				{
					pos[a] = m_StartPos[a] + l;
					double kv[3], ki[3];
					CalcGradingKappa(grading, ny, pos, Z0, kv, ki);
					gradV[ny][a][l] = kv[a];
					gradI[ny][a][l] = ki[a];
				}
			}
	}

	// the columns (x, y) of the PML on the build threads, each with its own parser of the grading
	m_Op->ParallelFor((size_t)m_numLines[0]*m_numLines[1], [&](unsigned int, size_t begin, size_t end) {
		FunctionParser grading;
		grading.Parse(m_GradFunc.c_str(), "D,dl,W,Z,N");
		unsigned int pos[3];
		unsigned int loc_pos[3];
		int nP,nPP;
		double kappa_v[3]={0,0,0};
		double kappa_i[3]={0,0,0};
		double eff_Mat[4];
		for (size_t col=begin; col<end; ++col)
		{
			loc_pos[0] = col/m_numLines[1];
			loc_pos[1] = col%m_numLines[1];
			pos[0] = loc_pos[0] + m_StartPos[0];
			pos[1] = loc_pos[1] + m_StartPos[1];
			vector<CSPrimitives*> vPrims = m_Op->GetPrimitivesBoundBox(pos[0], pos[1], -1, CSProperties::MATERIAL);
			for (loc_pos[2]=0; loc_pos[2]<m_numLines[2]; ++loc_pos[2])
			{
				pos[2] = loc_pos[2] + m_StartPos[2];
				for (int n=0; n<3; ++n)
				{
					m_Op->Calc_EffMatPos(n,pos,eff_Mat,vPrims);
					if (m_Op_Cyl)
						CalcGradingKappa(grading, n, pos,Z0 ,kappa_v ,kappa_i);
					else
						for (int a=0; a<3; ++a)
						{
							kappa_v[a] = gradV[n][a][loc_pos[a]];
							kappa_i[a] = gradI[n][a][loc_pos[a]];
						}
					nP = (n+1)%3;
					nPP = (n+2)%3;
					// if eff_Mat[1] > 1e3 assume a metal and disable PML to continue a signal layer
					// sigma > 1000 S/m is "very lossy" already...
					if (((kappa_v[0]+kappa_v[1]+kappa_v[2])!=0) && (eff_Mat[1]<1e3))
					{
						ShiftKappa(n, alphaKappa, kappa_v);
						//check if pos is on PEC
						if ( (m_Op->GetVV(n,pos[0],pos[1],pos[2]) + m_Op->GetVI(n,pos[0],pos[1],pos[2])) != 0 )
						{
							//modify the original operator to perform eq. (7.85) by the main engine (EC-FDTD: equation is multiplied by delta_n)
							//the engine extension will replace the original voltages with the "voltage flux" (volt*eps0) prior to the voltage updates
							//after the updates are done the extension will calculate the new voltages (see below) and place them back into the main field domain
							m_Op->SetVV(n,pos[0],pos[1],pos[2], (2*EPS0 - kappa_v[nP]*dT) / (2*EPS0 + kappa_v[nP]*dT) );
							m_Op->SetVI(n,pos[0],pos[1],pos[2], (2*EPS0*dT) / (2*EPS0 + kappa_v[nP]*dT) * m_Op->GetEdgeLength(n,pos) / m_Op->GetEdgeArea(n,pos) );


							//operators needed by eq. (7.88) to calculate new voltages from old voltages and old and new "voltage fluxes"
							GetVV(n,loc_pos)   = (2*EPS0 - kappa_v[nPP]*dT) / (2*EPS0 + kappa_v[nPP]*dT);
							GetVVFN(n,loc_pos) = (2*EPS0 + kappa_v[n]*dT)   / (2*EPS0 + kappa_v[nPP]*dT)/eff_Mat[0];
							GetVVFO(n,loc_pos) = (2*EPS0 - kappa_v[n]*dT)   / (2*EPS0 + kappa_v[nPP]*dT)/eff_Mat[0];
						}
					}
					else
					{
						//disable upml
						GetVV(n,loc_pos) = m_Op->GetVV(n,pos[0],pos[1],pos[2]);
						m_Op->SetVV(n,pos[0],pos[1],pos[2], 0 );
						GetVVFO(n,loc_pos) = 0;
						GetVVFN(n,loc_pos) = 1;
					}

					if ((kappa_i[0]+kappa_i[1]+kappa_i[2])!=0)
					{
						ShiftKappa(n, alphaKappa, kappa_i);
						//check if pos is on PMC
						if ( (m_Op->GetII(n,pos[0],pos[1],pos[2]) + m_Op->GetIV(n,pos[0],pos[1],pos[2])) != 0 )
						{
							//modify the original operator to perform eq. (7.89) by the main engine (EC-FDTD: equation is multiplied by delta_n)
							//the engine extension will replace the original currents with the "current flux" (curr*mu0) prior to the current updates
							//after the updates are done the extension will calculate the new currents (see below) and place them back into the main field domain
							m_Op->SetII(n,pos[0],pos[1],pos[2], (2*EPS0 - kappa_i[nP]*dT) / (2*EPS0 + kappa_i[nP]*dT) );
							m_Op->SetIV(n,pos[0],pos[1],pos[2], (2*EPS0*dT) / (2*EPS0 + kappa_i[nP]*dT) * m_Op->GetEdgeLength(n,pos,true) / m_Op->GetEdgeArea(n,pos,true) );

							//operators needed by eq. (7.90) to calculate new currents from old currents and old and new "current fluxes"
							GetII(n,loc_pos)   = (2*EPS0 - kappa_i[nPP]*dT) / (2*EPS0 + kappa_i[nPP]*dT);
							GetIIFN(n,loc_pos) = (2*EPS0 + kappa_i[n]*dT)   / (2*EPS0 + kappa_i[nPP]*dT)/eff_Mat[2];
							GetIIFO(n,loc_pos) = (2*EPS0 - kappa_i[n]*dT)   / (2*EPS0 + kappa_i[nPP]*dT)/eff_Mat[2];
						}
					}
					else
					{
						//disable upml
						GetII(n,loc_pos) = m_Op->GetII(n,pos[0],pos[1],pos[2]);
						m_Op->SetII(n,pos[0],pos[1],pos[2], 0 );
						GetIIFO(n,loc_pos) = 0;
						GetIIFN(n,loc_pos) = 1;
					}
				}
			}
		}
	});
	return true;
}

// the PML's own voltage coefficient of an edge, NULL outside the PML and where it is disabled
FDTD_FLOAT* Operator_Ext_UPML::FindVoltCoeff(int n, const unsigned int pos[3]) const
{
	unsigned int l[3];
	for (int a=0; a<3; ++a)
	{
		if ((pos[a]<m_StartPos[a]) || (pos[a]>=m_StartPos[a]+m_numLines[a]))
			return NULL;
		l[a] = pos[a] - m_StartPos[a];
	}
	if (vvfn(n, l[0], l[1], l[2])==1)
		return NULL;   // disabled, see BuildExtension()
	return &vv(n, l[0], l[1], l[2]);
}

Engine_Extension* Operator_Ext_UPML::CreateEngineExtention()
{
	Engine_Ext_UPML* eng_ext = new Engine_Ext_UPML(this);
	return eng_ext;
}

void Operator_Ext_UPML::ShowStat(ostream &ostr)  const
{
	Operator_Extension::ShowStat(ostr);

	ostr << " PML range\t\t: " << "[" << m_StartPos[0]<< "," << m_StartPos[1]<< "," << m_StartPos[2]<< "] to ["
	<<  m_StartPos[0]+m_numLines[0]-1 << "," << m_StartPos[1]+m_numLines[1]-1 << "," << m_StartPos[2]+m_numLines[2]-1 << "]" << endl;
	ostr << " Grading function\t: \"" << m_GradFunc << "\"" << endl;
}
