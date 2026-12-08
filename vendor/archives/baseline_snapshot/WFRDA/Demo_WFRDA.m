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
data_nameori='Example_WFRDA';
data_name='Example_WFRDA';

eval(['load ' data_nameori ';']);% 最后一列为决策属性

Dataori=Example;%将数据传给Data，方便后面引用

%%标准化原始数据
trandata=Dataori;%初始化
trandata(:,2:3)=normalize(trandata(:,2:3),'range');
% trandata=FCM_Discretization(trandata,3);
%X_tem=[1,2,5,6];

sigma=0.5;

tic;
out_scores=WFRDA(trandata(:,1:end-1),sigma)
T1=toc
tic;
out_scores=WFRDA_v1(trandata(:,1:end-1),sigma)
T2=toc
