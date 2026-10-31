
clc;
clear;
close all
format long;

load subdatalists.mat
 all_outlier_data={};%所有算法对比结果
 all_outlier_data{1,1}= 'ID';
 all_outlier_data{1,2}='Subdata';
for subdata_j=1:length(subdatalists)
  all_outlier_data{subdata_j+1,1}= subdata_j;
 all_outlier_data{subdata_j+1,2}=subdatalists{subdata_j};
 eval(['load ' data_nameori]);
 eval(['load ' subdata_name{i} ';']);
  X=X_tem;
  subdata=trandata(X,:);
[n,m]=size(subdata);


end
save('all_outlier_data','all_outlier_data')
xlswrite('all_outlier_data',all_outlier_data)



