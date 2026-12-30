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

#include "operator_extension.h"
#include "FDTD/operator.h"
#include "FDTD/operator_cylinder.h"

#include <algorithm>
#include <cmath>
#include <complex>

using namespace std;

Operator_Extension::Operator_Extension(Operator* op)
{
	m_Op = op;
	m_Active = true;

	m_CC_R0_included = false;
	m_Op_Cyl = dynamic_cast<Operator_Cylinder*>(op);
	if (m_Op_Cyl)
		m_CC_R0_included=m_Op_Cyl->GetR0Included();
	m_Eng_Ext = NULL;
}

Operator_Extension::~Operator_Extension()
{
}

Operator_Extension::Operator_Extension(Operator* op, Operator_Extension* op_ext)
{
	UNUSED(op_ext);
	m_Op = op;
	m_Op_Cyl = dynamic_cast<Operator_Cylinder*>(op);
	m_Active = op_ext->m_Active;
	if (m_Op_Cyl)
		m_CC_R0_included=m_Op_Cyl->GetR0Included();
	m_Eng_Ext = NULL;
}

// What resonates between phase and 10*phase counts as 10 % below its resonance, if it carries more
// there: compared with the permittivity of a cell that is the current of about five times the static
// permittivity of a pole. Closer to the resonance weak poles would count, too, so this is also where a
// resonance right at phase counts.
double Operator_Extension::GetSeriesCurrent(double R, double L, double invC, double phase)
{
	auto current = [=](double p) {return phase/p/std::abs(std::complex<double>(R, p*L - invC/p));};
	const double nearPeak = 0.9*std::sqrt(invC/L);
	if (nearPeak>phase)
		return std::max(current(phase), current(std::min(10*phase, nearPeak)));
	return current((1.25*nearPeak>phase) ? nearPeak : phase);
}

void Operator_Extension::ShowStat(ostream &ostr) const
{
	ostr << "--- " << GetExtensionName() << " ---" << endl;
}
