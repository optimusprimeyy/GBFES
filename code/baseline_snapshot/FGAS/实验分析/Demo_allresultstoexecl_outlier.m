clc;
clear;
close all
format long;

load all_datalists_outlier.mat

%outlier_method={'DIS','COF','fastABOD','INFLO','kNN','LDOF','LOF','LoOP','ODIN','DCROD','ECOD','HBOS','IForest','ROD','VOS','OutRanka','WNINOD','GrC','IE','SEQ','ODGrCR','WDOD','DFNO'};
%outlier_method={'DIS','COF','fastABOD','INFLO','kNN','LDOF','LOF','LoOP','ODIN','DCROD','ECOD','HBOS','IForest','ROD','VOS','OutRanka','WNINOD','GrC','SEQ','ODGrCR','WDOD','DFNO'};

outlier_method={'DIS','COF','fastABOD','INFLO','kNN','LDOF','LOF','LoOP','ODIN','DCROD','ECOD','HBOS','IForest','VOS','OutRanka','WNINOD','FGAS'};
all_outlier_result={};%所有算法对比结果
all_outlier_result{1,1}= 'ID';
all_outlier_result{1,2}='dataset';
%used_data =find(ismember(datalists,usedoutlierresultWFRDA)==1);
used_data =[29:33 35 37:39 42 44:47 51:52 54:58 59:62];
for data_j=1:length(used_data)
    all_outlier_result{data_j+1,1}= data_j;
    all_outlier_result{data_j+1,2}=datalists{used_data(data_j)};
    eval(['load ' datalists{used_data(data_j)}]);
    labels=trandata(:,end);
    for outlier_method_j=1:length(outlier_method)
        eval(['load ' datalists{used_data(data_j)} '_' outlier_method{outlier_method_j}]); 
       
        AUC=evaluation_outlier(opt_out_scores(:,1),labels); 
        
        all_outlier_result{1,length(outlier_method)+3}='Number_of_object';
        all_outlier_result{data_j+1,length(outlier_method)+3}=size(opt_out_scores,1);
        
        all_outlier_result{1,outlier_method_j+2}=outlier_method{outlier_method_j};
        all_outlier_result{data_j+1,outlier_method_j+2}=AUC;
    end
end
%%
save('all_outlier_result_FGAS','all_outlier_result')
xlswrite('all_outlier_result_FGAS',all_outlier_result)



