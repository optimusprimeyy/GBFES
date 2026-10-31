%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%1计时等声明%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% tic; %计时开始
clc;
clear
clear all;
format shortG;
%% %加载路径
currentFolder = pwd;
addpath(genpath(currentFolder));
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%2导入数据%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
data_nameori='sonar_M_10variant1';
data_name='sonar_M_10variant1';

eval(['load ' data_nameori ';']);% 最后一列为决策属性

Dataori=trandata;%将数据传给Data，方便后面引用

%%标准化原始数据
trandata=Dataori;%初始化
% trandata(:,1:2)=normalize(trandata(:,1:2),'range');
% trandata=FCM_Discretization(trandata,3);
%X_tem=[1,2,5,6];
ROC_AUC=[];
for sigma=0.1:0.1:2
    sigma
tic;
out_scores=WFRDA(trandata(:,1:end-1),sigma);
T=toc;
labels=trandata(:,end);
%%
ROC_AUC=[ROC_AUC evaluation_outlier(1-out_scores,labels)]
end

