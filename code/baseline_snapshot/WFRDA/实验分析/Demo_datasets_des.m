
clc;
clear;
close all
format long;

load used_datalists_WFRDA.mat

load used_datalists_arr_WFRDA.mat

 Datasets_des={};%所有算法对比结果
 Datasets_des{1,1}= 'ID';
 Datasets_des{1,2}='OriData';
 Datasets_des{1,3}='Arr.';
 Datasets_des{1,4}='Number_of_attribute';
 Datasets_des{1,5}='Object_num';
 Datasets_des{1,6}='Outlier_num';
 Datasets_des{1,7}='Type';
for data_j=1:length(used_datalists)
 Datasets_des{data_j+1,1}= data_j;
 Datasets_des{data_j+1,2}=used_datalists{data_j};
 Datasets_des{data_j+1,3}=used_datalists_arr{data_j};
 eval(['load ' used_datalists{data_j}]);

 [n,m]=size(trandata);
 
 labels=trandata(:,end);
 b=unique(labels);
 c=histc(labels,b);
 [~,index]=min(c);
 Datasets_des{data_j+1,4}=m-1;
 Datasets_des{data_j+1,5}=n;
 Datasets_des{data_j+1,6}=c(index);

 min_col=floor(min(trandata));
 nominal_num=length(find(min_col~=0))-1;

 if nominal_num==m-1
 Datasets_des{data_j+1,7}='nominal';
 elseif nominal_num==0
 Datasets_des{data_j+1,7}='numeric'; 
 else
 Datasets_des{data_j+1,7}='mixed';
 end

end     
save('Datasets_des_WFRDA','Datasets_des')
xlswrite('Datasets_des_WFRDA',Datasets_des)



