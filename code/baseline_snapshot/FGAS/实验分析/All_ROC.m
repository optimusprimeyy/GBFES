 clear all
clc

%%导入数据
load used_datalists_FGAS.mat

load used_datalists_arr_FGAS.mat

outlier_method={'DIS','COF','fastABOD','INFLO','kNN','LDOF','LoOP','ODIN','DCROD','ECOD','IForest','OutRanka','WNINOD','FGAS'};
outlier_method_name={'DIS','COF','FastABOD','INFLO','kNN','LDOF','LoOP','ODIN','DCROD','ECOD','IForest','OutRanka','WNINOD','FGAS'};
% line_type={'v-','o-','>-', '*-','s-','^-','d-','p-','bX-','k+-'};
%line_type={'r-','g-','b-', 'c-','m-','r--','g--','b--','c--','k-'};
line_type={'r-','g-','c-', 'm-','-','-','-','-','-','-','-','-','b-','k-'};
% C1=colorcube(10);
% C2=parula(10);

% C=[C1([3:6 8],:); C2(1:4,:); C1(7,:)];

% C=[1 0 0;
%    0 1 0;
%    0 0 1;
%    0.5 0.5 0.5;
%    0.242200000000000,0.150400000000000,0.660300000000000;
%    0.280333333333333,0.278233333333333,0.922100000000000;
%    0.244033333333333,0.435833333333333,0.998833333333333;
%    0.154000000000000,0.590200000000000,0.921800000000000;
%    0.0296666666666667,0.708166666666667,0.816333333333333;
%    0 0 0;
%     ];

for data_j=1:length(used_datalists)
    data_nameori=used_datalists{data_j};
    for outlier_method_j=1:length(outlier_method)
    eval(['load ' data_nameori]);
    labels=trandata(:,end);
    eval(['load ' data_nameori '_' outlier_method{outlier_method_j}]); 
    [~,~,~,~,ROC_x,ROC_y]=evaluation_outlier(opt_out_scores(:,1),labels);

ROC_x=ROC_x'*100;
ROC_y=ROC_y'*100;
n=size(ROC_x,1);

tempx=ROC_x(1);
tempy=ROC_y(1);
intemp=[];

xi=1;
yi=1;

for i=2:n-1
    if ROC_x(i)~=tempx
    xi=[xi;i];
    tempx=ROC_x(i);
    else
        if ROC_x(i)~=ROC_x(i+1)
          xi=[xi;i];
        end
    end
    if ROC_y(i)~=tempy
    yi=[yi;i];
    tempy=ROC_y(i);
    else
        if ROC_y(i)~=ROC_y(i+1)
          yi=[yi;i];
        end
    end
end
ai=intersect(xi,yi);

intemp=union(intemp,yi);

plot(ROC_x(ai),ROC_y(ai),line_type{outlier_method_j},'LineWidth',1.2)
% plot(ROC_x(ai),ROC_y(ai),'LineWidth',1.2,'Color', C(outlier_method_j, :))
hold on
end
ylabel('TPR(\mu) (%)','fontsize',12)
xlabel({'FPR(\mu) (%)'},'fontsize',12)
legend(outlier_method_name{1:end},'Location','Southeast','fontsize',10);

currentFolder = pwd;
save_path=[currentFolder,'\Figures', '\'];
% mkdir(save_path)

saveas(gcf,[save_path used_datalists_arr{data_j} '_ROC'], 'fig');
saveas(gcf,[save_path used_datalists_arr{data_j} '_ROC'], 'epsc');
close;
clear gcf
end