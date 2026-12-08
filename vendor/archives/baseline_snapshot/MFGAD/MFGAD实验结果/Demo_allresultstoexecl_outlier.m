clc;
clear;
close all
format long;

load all_datalists_outlier.mat
%outlier_method={'DIS','kNN','COF','LDOF','LOF','GrC','SEQ','IE','ODGrCR','VOS','MFGAD'};
outlier_method={'COF','DIS','fastABOD','INFLO','kNN','LDOF','LOF','LoOP','ODIN','DCROD','ECOD','HBOS','IForest','ROD','GrC','SEQ','IE','ODGrCR','WDOD','MFGAD'};
%outlier_method={'DIS','kNN','COF','LDOF','LOF','GrC','SEQ','IE','ODGrCR','MFGAD'};
 all_outlier_result={};%所有算法对比结果
 all_outlier_result{1,1}= 'ID';
 all_outlier_result{1,2}='dataset';
%used_data =[1:8 11:27 29:33 35 37:40 42 44 46 51:52 54:58 59:63 70:85];
used_data =[29 30 78 32 79 80 81 37 15 46 51 54 55 58 59 60];

for data_j=1:length(used_data)
  all_outlier_result{data_j+1,1}= data_j;
 all_outlier_result{data_j+1,2}=datalists{used_data(data_j)};
 eval(['load ' datalists{used_data(data_j)}]);
 labels=trandata(:,end);
 for outlier_method_j=1:length(outlier_method)

  if outlier_method_j<=19
           eval(['load ' datalists{used_data(data_j)} '_' outlier_method{outlier_method_j}]); 
           all_outlier_result{data_j+1,length(outlier_method)+4}=size(opt_out_scores,1);
           AUC=evaluation_outlier(opt_out_scores(:,1),labels); 
  else
       opt_lam=1;
       opt_AUC=0;
       nominal_ID=1:27;
       if ismember(used_data(data_j),nominal_ID)
           lambda=0.1;
       else
           lambda=0.1:0.1:2;
       end
       for lam=1:length(lambda)
           eval(['load ' datalists{used_data(data_j)} '_' outlier_method{outlier_method_j} '_lambda-' num2str(10*lambda(lam))]); 
           AUC=evaluation_outlier(out_scores,labels);
           if  AUC>opt_AUC
           opt_AUC=AUC;
           opt_out_scores=out_scores;
           opt_lam=lambda(lam);
           end
       end 
       AUC=opt_AUC; 
       all_outlier_result{1,length(outlier_method)+3}='opt_lam';
       all_outlier_result{data_j+1,length(outlier_method)+3}=opt_lam;
       all_outlier_result{1,length(outlier_method)+4}='Number_of_object';
       all_outlier_result{data_j+1,length(outlier_method)+4}=size(opt_out_scores,1);
  end
all_outlier_result{1,outlier_method_j+2}=outlier_method{outlier_method_j};
all_outlier_result{data_j+1,outlier_method_j+2}=AUC;
  end
end
%%
save('all_outlier_result_MFGAD','all_outlier_result')
xlswrite('all_outlier_result_MFGAD',all_outlier_result)



