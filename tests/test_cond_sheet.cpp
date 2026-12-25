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

// The parameters of the conducting sheet model against the exact impedance of a sheet
// z/tanh(z), z = (1+j)*sqrt(w), from w=0 up to the stop value of each row (above 6000: over a range of 6000)

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>

#include "FDTD/extensions/cond_sheet_parameter.h"

int main()
{
	bool ok = true;
	for (unsigned int n=0; n<numOptPara; ++n)
	{
		const double start = (omega_stop[n]>6000) ? omega_stop[n]/6000 : 1e-3;
		double err_R = 0, err_X = 0;
		for (int i=0; i<=1000; ++i)
		{
			const double w = start*pow(omega_stop[n]/start, i/1000.0);
			const std::complex<double> z = std::complex<double>(1,1)*sqrt(w);
			const std::complex<double> exact = z/tanh(z);
			std::complex<double> Y = g[n];
			for (unsigned int b=0; b<numBranches; ++b)
				Y += 1.0/std::complex<double>(r[b][n], w*l[b][n]);
			err_R = std::max(err_R, fabs((1.0/Y).real()/exact.real()-1));
			err_X = std::max(err_X, fabs((1.0/Y).imag()/exact.imag()-1));
		}
		// copper up to 20 GHz: w = 370 for 18 um, 1400 for 35 um, 5600 for 70 um
		const double limit = (omega_stop[n]<200) ? 0.002 : (omega_stop[n]<2000) ? 0.02
		                   : (omega_stop[n]<6000) ? 0.043 : 0.07;
		if ((err_R>limit) || (err_X>2.1*limit))
		{
			std::cerr << "FAIL: omega_stop " << omega_stop[n] << ": R off by " << err_R*100
			          << " %, X by " << err_X*100 << " %" << std::endl;
			ok = false;
		}
	}
	return ok ? 0 : 1;
}
