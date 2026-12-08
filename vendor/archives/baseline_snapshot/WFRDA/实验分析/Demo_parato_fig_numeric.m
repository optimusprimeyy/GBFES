clear
clc

load used_datalists_WFRDA.mat
load used_datalists_arr_WFRDA.mat
 
sigma=0.1:0.1:2;
used_mixed_datalists=[3 4 8 17:19 22:24];
%line_width={'v-','o-','>-','*-','s-','^-','d-','p-','bX-','k+-'};
line_width={'v-','o-','>-','*-','s-','^-','d-','p-','bX-','k+-'};
line_width_i=1;
for data_j=used_mixed_datalists
    eval(['load ' used_datalists{data_j}]);
    labels=trandata(:,end); 
    ROC_AUC=[];
    for sigma_i=1:length(sigma)
    eval(['load ' used_datalists{data_j} '_WFRDA_sigma-' num2str(sigma(sigma_i)*10)]); 
    ROC_AUC_tem=evaluation_outlier(out_scores, labels);
    ROC_AUC=[ROC_AUC ROC_AUC_tem];
    end
    H=plot(sigma,ROC_AUC,line_width{line_width_i},'LineWidth',1.2);
    hold on
    line_width_i=line_width_i+1;
end
set(gca,'yTickLabel',num2str(get(gca,'yTick')','%.3f'))%坐标轴刻度设置有效位数
ylabel('AUC','fontsize',12)
xlabel({'\sigma'},'fontsize',12)
legend(used_datalists_arr(used_mixed_datalists),'Location','Southeast','fontsize',10);

saveas(gcf,'WFRDA_sigma_numeric', 'fig');
saveas(gcf,'WFRDA_sigma_numeric', 'epsc');
close;
clear gcf



