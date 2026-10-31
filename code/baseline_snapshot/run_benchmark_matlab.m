function run_benchmark_matlab(method,python_executable)
% MATLAB entry uses exactly the same Python-generated shared splits.
if nargin<2
    python_executable=getenv('BENCHMARK_PYTHON');
    if isempty(python_executable)
        python_executable='python';
    end
end
root=fileparts(mfilename('fullpath'));
if ispc
    matlab_executable=fullfile(matlabroot,'bin','matlab.exe');
else
    matlab_executable=fullfile(matlabroot,'bin','matlab');
end
command=sprintf('"%s" "%s" --methods %s --matlab-executable "%s"',...
    python_executable,fullfile(root,'run_benchmark.py'),method,matlab_executable);
status=system(command);
assert(status==0,'Benchmark failed; inspect console output');
end
