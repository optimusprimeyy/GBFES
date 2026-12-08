%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%1计时等声明%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
tic; %计时开始
% clf; %清除图片
clc;
clear;
format rat;
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%2导入数据%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
load datalist_outlier.mat;
for j=23:24
    data_nameori=datalist{j};
eval(['load ' data_nameori]);% 最后一列为决策属性

opt_delta=1;
opt_AUC=0;
opt_time=0;

for delta=0.1
    disp(['delta=' num2str(delta)])
tic;
out_score=MFGAD(trandata(:,1:end-1),delta);
T=toc;
label=trandata(:,end);
out_score=[out_score label(out_score(:,1))];
save([data_nameori(1:3) 'lamda-' num2str(10*delta)],'out_score')
[~,~,~,~,AUC]=ROC_AUC(out_score);
 if  AUC>opt_AUC
     opt_AUC=AUC;
     opt_out_score=out_score;
     opt_delta=delta;
     opt_time=T;
 end
end

opt_out_score_execl=opt_out_score;

opt_out_score_execl(1,4:6)=[opt_delta opt_AUC opt_time];

title={'Object' 'opt_out_score' 'class' 'opt_delta' 'opt_AUC' 'opt_time' };
xlswrite(data_nameori(1:3),title);
xlswrite(data_nameori(1:3),opt_out_score_execl,'','A2');

save(data_nameori(1:3),'opt_out_score')
end