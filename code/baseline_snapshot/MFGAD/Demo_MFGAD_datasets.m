format shortG
data_nameori='cardio';
data_name='cardio';

eval(['load ' data_nameori ';']);

Dataori=trandata;

trandata=Dataori;
% trandata(:,2:3)=normalize(trandata(:,2:3),'range');
lam=1;

labels=trandata(:,end);

tic
out_factors=MFGAD(trandata(:,1:end-1),lam);
toc
ROC_AUC=evaluation_outlier(out_factors,labels)

tic
out_factors_v1=MFGAD_v1(trandata(:,1:end-1),lam);
toc
ROC_AUC_v1=evaluation_outlier(out_factors_v1,labels)