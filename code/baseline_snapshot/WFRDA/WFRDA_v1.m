%%%% A weighted fuzzy rough density-based anomaly (WFRDA) algorithm
%%% Please refer to the following papers: 
%%% A weighted fuzzy rough density-based anomaly,2022
function WFDens=WFRDA_v1(data,sigma)
%%%input:
% data is data matrix without decisions, where rows for samples and columns for attributes. 
%%%output
% Weighted density,i.e.,inlier score
[n,m]=size(data); % n为样本数 m为属性个数(最后一列为决策属性)

delta=zeros(1,m);%Initialize the radius  
for j=1:m
    if min(data(:,j))==0&&max(data(:,j))==1
     delta(j)=sigma; %Find the radius of the numeric feature
    end
end

E=zeros(1,m);%complement entropy

%% Compute relation matrices and complement entropy with a single attribute
for k=1:m
    rm=[];
    eval(['RM' num2str(k) '=zeros(n,n);']);
    x=data(:,k); 
    for i=1:n      
          for j=1:i
              rm(i,j)=wfrda_kersim(x(i),x(j),delta(k)); %Compute relation matrice
              rm(j,i)=rm(i,j);
          end
    end
eval(['RM' num2str(k) '=rm;']);
E(k)=-sum((1/n)*log2(sum(rm,2)./n));%Compute fuzzy entropy
end
%%
FADens=zeros(n,m);
for j=1:m
rm_temp=eval(['RM' num2str(j)]);
FADens(1:n,j)=sum(rm_temp,2)./n;
end
%%
W=E./sum(E);
WFDens=zeros(n,1);
for i=1:n
    WFDens(i)=sum((1-FADens(i,:)).*W);
end
end
