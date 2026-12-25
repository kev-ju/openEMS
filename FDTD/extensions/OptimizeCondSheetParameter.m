function OptimizeCondSheetParameter
% function OptimizeCondSheetParameter
% 
% internal openEMS function to create the "cond_sheet_parameter.h" header
% file containing optimized parameter values for the conducting sheet model
%
% The admittance of a sheet, tanh((1+1j)*sqrt(w))/((1+1j)*sqrt(w)) with
% w = omega/w0, is fitted by a conductance and R-L branches in parallel, for
% all frequencies up to omega_stop (above 6000: from omega_stop/6000 on).
%
% Needs lsqnonlin: the Optimization Toolbox or Octave's package optim.
%
% (c) 2012: Thorsten Liebig, thorsten.liebig@gmx.de


close all
clear
clc

numPara = 30;
numBranches = 4;
factor = 1.5;
omega_stop = 20*factor.^(0:numPara-1);

options = optimset('MaxFunEvals',50000,'MaxIter',1000,'TolFun',1e-12,'TolX',1e-10,'Display','off');

% start with the first branches of the exact admittance
R = (2*(1:numBranches)-1).^2*pi^2/8;
L = ones(1,numBranches);
X = log([0.05 R L]);

for p = 1:numPara
    omega_start = 0.1; % nothing changes below
    if (omega_stop(p)>6000)
        omega_start = omega_stop(p)/6000;
    end
    omega = logspace(log10(omega_start),log10(omega_stop(p)),150);

    % a smaller L needs more capacitance for stability, too much for a thin film
    lb = log([1e-9 1e-3*ones(1,numBranches) 17/omega_stop(p)*ones(1,numBranches)]);
    ub = log([10 1e9*ones(1,numBranches) 100*ones(1,numBranches)]);
    X = min(max(X(:).',lb+1e-6),ub-1e-6);

    % least squares of rising powers of the error, for a small largest error
    max_err = 1;
    for power = [1 2 4 6 8]
        X = lsqnonlin(@(X)sign(CalcError(omega,X)).*abs(CalcError(omega,X)/max_err).^power,X,lb,ub,options);
        max_err = max(abs(CalcError(omega,X)));
    end

    [err, err_R, err_X] = CalcError(omega,X);
    fprintf('omega_stop %g: largest error of R %.2f %%, of X %.2f %%\n', ...
        omega_stop(p),100*max(abs(err_R)),100*max(abs(err_X)));

    g(p) = exp(X(1));
    r(:,p) = exp(X(2:numBranches+1));
    l(:,p) = exp(X(numBranches+2:end));
end

%% write to file
fid = fopen('cond_sheet_parameter.h','w');

fprintf(fid,'// This is a list of conducting sheet model parameter for different ranges of omega = w/w0\n');
fprintf(fid,'// This file was created automatically using Matlab: OptimizeCondSheetParameter.m \n');
fprintf(fid,'// Do not change this file! \n');
fprintf(fid,'// Creation: %s \n\n',datestr(now));

fprintf(fid,'const unsigned int numOptPara=%d;\n',numPara);
fprintf(fid,'const unsigned int numBranches=%d;\n',numBranches);
fprintf(fid,'const double omega_stop[numOptPara]={%s};\n',List(omega_stop));
fprintf(fid,'const double g[numOptPara]={%s};\n',List(g));
for n = 1:numBranches
    r_str{n} = ['{' List(r(n,:)) '}'];
    l_str{n} = ['{' List(l(n,:)) '}'];
end
fprintf(fid,'const double r[numBranches][numOptPara]={\n%s};\n',strjoin(r_str,sprintf(',\n')));
fprintf(fid,'const double l[numBranches][numOptPara]={\n%s};\n',strjoin(l_str,sprintf(',\n')));

fclose(fid);

function str = List(values)
% the values as a list for the header
str = sprintf('%.10g,',values);
str = str(1:end-1);

function [err, err_R, err_X] = CalcError(omega, X)
% relative errors of the resistance and the reactance; those of the resistance,
% which makes the loss, count twice
n = (numel(X)-1)/2;
Ys = tanh((1+1j)*sqrt(omega))/(1+1j)./sqrt(omega);
Y = exp(X(1))*ones(size(omega));
for b = 1:n
    Y = Y + 1./(exp(X(1+b))+1j*omega*exp(X(1+n+b)));
end
err_R = real(1./Y)./real(1./Ys)-1;
err_X = imag(1./Y)./imag(1./Ys)-1;
err = [err_R err_X/2];
