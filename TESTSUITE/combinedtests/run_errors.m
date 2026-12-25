function pass = run_errors(varargin)
%pass = run_errors(<key>, <value>, ...)
%
% RunOpenEMS has to raise an error if openEMS fails, and only then, however
% its output is shown and logged.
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

mesh.x = 0:5;
mesh.y = 0:5;
mesh.z = 0:5;
CSX = DefineRectGrid(InitCSX(), 1e-3, mesh);
CSX = AddExcitation(CSX, 'excitation', 0, [0 0 1]);
CSX = AddBox(CSX, 'excitation', 0, [2 2 2], [2 2 3]);
FDTD = SetGaussExcite(InitFDTD('NrTS', 10), 1e9, 1e9);
FDTD = SetBoundaryCond(FDTD, {'PEC','PEC','PEC','PEC','PEC','PEC'});
WriteOpenEMS([Sim_Path '/box.xml'], FDTD, CSX);
WriteOpenEMS([Sim_Path '/no_mesh.xml'], FDTD, InitCSX());

% file, openEMS option, does openEMS fail?, a part of its output (that of an error goes to stderr)
runs = {'box.xml',     '',                0, 'Setup time'; ...
        'box.xml',     '--no-simulation', 0, 'FDTD timestep'; ...
        'no_mesh.xml', '',                1, 'at least 3 disc-lines'; ...
        'missing.xml', '',                1, 'ParseFDTDSetup failed'};
log = struct('LogFile', 'openEMS.log');
settings = {struct(), struct('Silent', 0), struct('Silent', 1), ...
            log, setfield(log, 'Silent', 0), setfield(log, 'Silent', 1)};
log_file = [Sim_Path '/openEMS.log'];
test_path = pwd();
pass = 1;
for s=settings
    for n=1:size(runs,1)
        if exist(log_file, 'file'), delete(log_file); end
        failed = 0;
        try
            RunOpenEMS(Sim_Path, runs{n,1}, [runs{n,2} ' ' opt.openEMS_opts], s{1});
        catch
            failed = 1;
        end
        cd(test_path);   % after an error RunOpenEMS leaves the simulation folder as the current one
        label = [runs{n,1} ' ' runs{n,2} ', Settings:' sprintf(' %s', fieldnames(s{1}){:})];
        pass = ts_check(label, failed == runs{n,3}, 'error: %d, expected: %d', failed, runs{n,3}) && pass;
        if isunix && isfield(s{1}, 'LogFile')
            found = ~isempty(strfind(fileread(log_file), runs{n,4}));
            pass = ts_check('its output is in the log', found) && pass;
        end
    end
end

pass = ts_finish(opt, mfilename, pass, Sim_Path);
end
