%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%1计时等声明%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% tic; %计时开始
clc;
clear
clear all;
format long;
%% %加载路径
% currentFolder = pwd;
% addpath(genpath(currentFolder));
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%2导入数据%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
load all_datalists_outlier.mat;
no_data_ID=[9 10 28 34 36 41 43 49 50 64:69];
for j=32:length(datalists) %11 58  1:length(datalists)
data_nameori=datalists{j};

    if ismember(j,no_data_ID)
       disp(['Dataset:' data_nameori ' 运行不出来！！！'])
       continue;
    end 

disp(['data:' data_nameori])

eval(['load ' data_nameori ';']);% 最后一列为决策属性

Dataori=trandata;%将数据传给Data，方便后面引用

%%标准化原始数据
trandata=Dataori;%初始化

ROC_AUC=[];
i=1;
for sigma=0.1:0.05:1
    out_scores=FGAS(trandata(:,1:end-1),sigma);
    labels=trandata(:,end);
    ROC_AUC(1,i)= evaluation_outlier(out_scores,labels);
    i=i+1;
end
max(ROC_AUC)
end

