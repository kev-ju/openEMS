function pass = sheet_max_freq(varargin)
%pass = sheet_max_freq(<key>, <value>, ...)
%
% A conducting sheet needs the max. frequency. A dirac and a step excitation
% have none of their own: openEMS has to warn, unless it was given to
% SetDiracExcite or SetStepExcite.
%
% See ts_options for the accepted options.
%
% openEMS testsuite
% -----------------
%
% See also run_testsuite, ts_options

% the shared check helpers, also when this test is run on its own
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'helperscripts'));

opt = ts_options(varargin{:});
Sim_Path = ts_sim_path(mfilename('fullpath'));

CSX = InitCSX();
mesh.x = 0:5;
mesh.y = 0:5;
mesh.z = 0:5;
CSX = DefineRectGrid(CSX, 1e-3, mesh);
CSX = AddExcitation(CSX, 'excitation', 0, [1 0 0]);
CSX = AddBox(CSX, 'excitation', 0, [0 0 1], [5 5 1]);
CSX = AddConductingSheet(CSX, 'sheet', 58e6, 18e-6);
CSX = AddBox(CSX, 'sheet', 10, [0 0 3], [5 5 3]);

Settings.LogFile = [Sim_Path '/openEMS.log'];
Settings.Silent  = 1;
pass = 1;
signals = {@SetDiracExcite, @SetStepExcite};
for n=1:2
    for f_max={{}, {10e9}}
        FDTD = signals{n}(InitFDTD('NrTS', 10), f_max{1}{:});
        FDTD = SetBoundaryCond(FDTD, {'PEC','PEC','PEC','PEC','PEC','PEC'});
        WriteOpenEMS([Sim_Path '/sheet.xml'], FDTD, CSX);
        RunOpenEMS(Sim_Path, 'sheet.xml', opt.openEMS_opts, Settings);
        warned = ~isempty(strfind(fileread(Settings.LogFile), 'no max. frequency'));
        pass = ts_check([func2str(signals{n}) ' and a sheet'], warned == isempty(f_max{1}), ...
                        'f_max given: %d, warning: %d', ~isempty(f_max{1}), warned) && pass;
    end
end

pass = ts_finish(opt, mfilename, pass, Sim_Path);
end
