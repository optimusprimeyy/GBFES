% Three common stratified splits; original entry has been backed up.
this_dir=fileparts(mfilename('fullpath'));
project_root=fileparts(this_dir);
addpath(project_root);
run_benchmark_matlab('FGAS');
