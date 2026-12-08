function benchmark_matlab_job(input_file,output_file,method)
% Input intentionally contains no test labels.
root=fileparts(mfilename('fullpath'));
addpath(fullfile(root,method));
d=load(input_file);
values=d.candidate_values(:);
aucs=zeros(size(values));
best_auc=-Inf;
best_index=1;
for i=1:numel(values)
    scores=score_method(method,d.x_train,values(i),logical(d.numeric_mask));
    assert(all(isfinite(scores)),'Nonfinite training scores');
    aucs(i)=binary_auc(d.y_train,scores);
    if aucs(i)>best_auc
        best_auc=aucs(i);
        best_index=i;
    end
end
selected_parameter=values(best_index);
train_auc=best_auc;
training_aucs=aucs;
% Lock the chosen parameter before evaluating held-out samples.
save(output_file,'selected_parameter','train_auc','training_aucs');
test_scores=score_method(method,d.x_test,selected_parameter,logical(d.numeric_mask));
assert(all(isfinite(test_scores)),'Nonfinite test scores');
save(output_file,'test_scores','-append');
end

function scores=score_method(method,data,parameter,numeric_mask)
if strcmp(method,'FGAS')
    % FGAS receives training-scaled numerical and unchanged nominal features.
    scores=FGAS(data,parameter);
else
    scores=feval(method,data,parameter,numeric_mask);
end
scores=scores(:);
assert(numel(scores)==size(data,1),'Score/sample length mismatch');
end

function auc=binary_auc(labels,scores)
labels=labels(:);scores=scores(:);
positive=labels==1;negative=labels==0;
assert(any(positive)&&any(negative),'AUC requires both classes');
ranks=tiedrank(scores);
n1=sum(positive);n0=sum(negative);
auc=(sum(ranks(positive))-n1*(n1+1)/2)/(n1*n0);
end
