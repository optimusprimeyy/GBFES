%%Fuzzy Rough Multi-granularity Anomaly Detection (FRMAD) algorithm
%%Please refer to the following papers: 
%%Yuan Zhong. Fuzzy Rough Multi-granularity Anomaly Detection,2021.
%%Uploaded by Yuan Zhong on Nov. 9, 2021. E-mail:yuanzhong2799@foxmail.com.
function FRMAF=MFGAD_v1(data,lammda)
%%%input:
% data is data matrix without decisions, where rows for samples and columns for attributes. 
% lammda is used to adjust the adaptive fuzzy radius.
%%%output
% fuzzy rough multi-granularity anomaly factor (FRMAF).

[n,m]=size(data);

delta=zeros(1,m);%初始化邻域半径  
for j=1:m
    if min(data(:,j))==0&&max(data(:,j))==1
     delta(j)=std(data(:,j),1)/lammda; %求数值型属性的邻域半径
    end
end
%%%%%%%%%%%%%compute fuzzy relation matrices with a single attribute%%%%%%%%%
for l=1:m
    col=l;
    r=[];
    eval(['ssr' num2str(col) '=[];']);
    for j=1:n      
        a=data(j,col);
        x=data(:,col);       
        for k=1:j
            r(j,k)=mfgad_kersim(a,x(k),delta(l));
            r(k,j)=r(j,k);
        end
    end
    eval(['ssr' num2str(col) '=r;']);
end 

E=[];
for l=1:m
    r1=eval(['ssr' num2str(l)]);
    E(l)=fuzzyentropy(r1);
end
[~,b_de]=sort(E,'descend');
[~,b_as]=sort(E,'ascend');

%%%%%%%%%%%%%%%%Compute fuzzy relations matrix on feature sequence
for l_1=m:-1:1
    eval(['ssr_dFSS' num2str(m-l_1+1) '=[];'])
    eval(['ssr_aFSS' num2str(m-l_1+1) '=[];'])
    temp_de=eval(['ssr' num2str(b_de(l_1))]);
    temp_as=eval(['ssr' num2str(b_as(l_1))]);
    for l_2=l_1:-1:1
    temp_de=min(temp_de,eval(['ssr' num2str(b_de(l_2))]));
    temp_as=min(temp_as,eval(['ssr' num2str(b_as(l_2))]));
    end
    eval(['ssr_dFSS' num2str(m-l_1+1) '=temp_de;'])
    eval(['ssr_aFSS' num2str(m-l_1+1) '=temp_as;'])
end

weight=zeros(n,m);
%weight_de=zeros(n,m);
%weight_as=zeros(n,m);

FG_de=zeros(n,m);
FG_as=zeros(n,m);

for l=1:m
    FSet=eval(['ssr' num2str(l)]);  
    FSet_de=eval(['ssr_dFSS' num2str(l)]);
    FSet_as=eval(['ssr_aFSS' num2str(l)]);
    for i=1:n
        weight(i,l)=sum(FSet(i,:))/n; 
       %weight_de(i,l)=sum(FSet_de(i,:)~=0)/n; 
       %weight_as(i,l)=sum(FSet_as(i,:)~=0)/n; 
        FG_de(i,l)=sum(FSet_de(i,:)); %存入weightA的第一列
        FG_as(i,l)=sum(FSet_as(i,:)); %存入weightA的第一列
    end
end
%%%
FGS_de=zeros(n,m-1);
FGS_as=zeros(n,m-1);
for l=2:m
    FGS_de_temp=(FG_de(:,l)-FG_de(:,l-1))./FG_de(:,l);
    
    FGS_as_temp=(FG_as(:,l)-FG_as(:,l-1))./FG_as(:,l);
    FGS_de(1:length(FGS_de_temp),l-1)=FGS_de_temp;%
    FGS_as(1:length(FGS_as_temp),l-1)=FGS_as_temp;%
end
%%%
FRMAF=zeros(n,1);
for j=1:n
    FRMAF(j)=1-(sum(weight(j,:))/m)*sqrt((sum(FGS_de(j,:))+sum(FGS_as(j,:)))/(2*m-2));
end
end
