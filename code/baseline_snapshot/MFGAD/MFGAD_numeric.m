%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%1计时等声明%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic; %计时开始
% clf; %清除图片
clc;
clear;
format short;
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%2导入数据%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
load datalist_outlier.mat;
for j=23
data_nameori=datalist{j};
eval(['load ' data_nameori]);% 最后一列为决策属性
disp(['Dataset:' data_nameori])

opt_delta=1;
opt_ROC_AUC=0;
opt_time=0;

for delta=0.1:0.1:2
    disp(['delta=' num2str(delta)])
tic;
out_scores=MFGAD(trandata(:,1:end-1),delta);
T=toc;
labels=trandata(:,end);
save([data_nameori '_MFGAD' '_lambda-' num2str(10*delta)],'out_scores')
ROC_AUC=evaluation_outlier(out_scores,labels);
 if  ROC_AUC>opt_ROC_AUC
     opt_ROC_AUC=ROC_AUC;
     opt_out_scores=out_scores;
     opt_delta=delta;
     opt_time=T;
 end
end

opt_out_scores(1,2:4)=[opt_delta opt_ROC_AUC opt_time];

title={'opt_out_scores' 'opt_delta' 'opt_ROC_AUC' 'opt_ime' };
xlswrite([data_nameori '_MFGAD'],title);
xlswrite([data_nameori '_MFGAD'],opt_out_scores,'','A2');

save([data_nameori '_MFGAD'],'opt_out_scores')
end