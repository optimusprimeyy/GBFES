clear
clc

 load used_datalists.mat
 load used_datalists_arr.mat
 
 lambda=0.1:0.1:2;
 used_mixed_datalists=[1 2 4 8 10:16];
 line_width={'v-','o-','>-','*-','s-','^-','d-','p-','bX-','k+-','--'};
for data_j=1:length(used_mixed_datalists)
    eval(['load ' used_datalists{used_mixed_datalists(data_j)}]);
    labels=trandata(:,end); 
    ROC_AUC=[];
    for lambda_i=1:length(lambda)
    eval(['load ' used_datalists{used_mixed_datalists(data_j)} '_MFGAD_lambda-' num2str(lambda(lambda_i)*10)]); 
    ROC_AUC_tem=evaluation_outlier(out_scores, labels);
    ROC_AUC=[ROC_AUC ROC_AUC_tem];
    end
    H=plot(lambda,ROC_AUC,line_width{data_j},'LineWidth',1.2);
    hold on
end
set(gca,'yTickLabel',num2str(get(gca,'yTick')','%.3f'))%坐标轴刻度设置有效位数
ylabel('AUC','fontsize',14)
xlabel({'\delta'},'fontsize',14)
legend(used_datalists_arr(used_mixed_datalists),'Location','Southeast','fontsize',12);

saveas(gcf,'OD-mixed', 'fig');
saveas(gcf,'OD-mixed', 'epsc');
close;
clear gcf



