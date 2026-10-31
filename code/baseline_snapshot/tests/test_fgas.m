function tests=test_fgas
tests=functiontests(localfunctions);
end

function setupOnce(testCase)
root=fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'FGAS'));
testCase.TestData.root=root;
end

function testZeroGraphAndSingleton(testCase)
verifyEqual(testCase,FGAS(ones(6,2),1),zeros(6,1));
verifyEqual(testCase,FGAS([0 .5],.4),0);
end

function testAllCandidateScoresFinite(testCase)
x=[0 .1; .1 .2; .2 .1; .7 .9; .9 .8; 1 1];
for sigma=0:.05:1
    scores=FGAS(x,sigma);
    verifySize(testCase,scores,[6 1]);
    verifyTrue(testCase,all(isfinite(scores)));
end
end

function testTrainSelectionAndHeldOutScores(testCase)
folder=tempname;
mkdir(folder);
cleanup=onCleanup(@()rmdir(folder,'s'));
x_train=[0 .1; .1 .2; .2 .1; .7 .9; .9 .8; 1 1];
y_train=[0;0;0;1;1;1];
x_test=[.05 .1; .15 .2; .8 .9; .95 .8];
numeric_mask=[true true];
candidate_values=0:.05:1;
input_file=fullfile(folder,'input.mat');
output_file=fullfile(folder,'output.mat');
save(input_file,'x_train','y_train','x_test','numeric_mask','candidate_values');
benchmark_matlab_job(input_file,output_file,'FGAS');
result=load(output_file);
training_aucs=zeros(size(candidate_values));
for i=1:numel(candidate_values)
    [~,~,~,training_aucs(i)]=perfcurve(y_train,FGAS(x_train,candidate_values(i)),1);
end
[best,index]=max(training_aucs);
verifyEqual(testCase,result.selected_parameter,candidate_values(index));
verifyEqual(testCase,result.train_auc,best,'AbsTol',1e-12);
verifyEqual(testCase,result.test_scores,FGAS(x_test,result.selected_parameter),'AbsTol',1e-12);
end
