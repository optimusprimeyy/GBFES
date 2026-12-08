%% Fuzzy granular anomaly detection using Markov random walk (FGAS) algorithm
%% Please refer to the following papers: 
%% Fuzzy granular anomaly detection using Markov random walk
function AS=FGAS(data,sigma)
%%%input:
% data is data matrix without decisions, where rows for samples and columns for attributes. 
% Numerical attributes should be normalized into [0,1]
% Nominal attributes be replaced by different integer values
% theta is a given parameter for the radius adjustment
%%%output
%　anomaly score　AS.

d=0.1;% damping factor

[n,m]=size(data);

phi=zeros(n,1);

Dis=zeros(n,n);
for j=1:m
sim=1-pdist2(data(:,j),data(:,j),'cityblock');
sim(sim<sigma)=0;
temp=sum(sim,2)./n;
Dis=Dis+pdist2(temp,temp);
end

A=Dis;
diag_A=sum(A,2);
% A zero transition graph contains no anomaly-ranking information.
if ~any(diag_A)
    AS=zeros(n,1);
    return;
end
assert(all(isfinite(diag_A)) && all(diag_A>0), ...
    'FGAS:NonfiniteTransition','Invalid transition graph');
B=diag(diag_A);
%P=inv(B)*A;
P=B\A;

pi_t=1/n*ones(1,n);
pi_t_temp=ones(1,n);
i=0;
while sum(abs(pi_t_temp-pi_t))>0.0001 %容错度
    pi_t_temp=pi_t;
    pi_t=d+(1-d)*pi_t*P;
    i=i+1;
    assert(all(isfinite(pi_t)), 'FGAS:NonfiniteIteration', ...
        'Random-walk scores became nonfinite');
    assert(i<=10000, 'FGAS:NoConvergence', ...
        'Random walk failed to converge within 10000 iterations');
end
%pi_t_w=pi_t.*diag_A';
pi_t_w=pi_t;
score_span=max(pi_t_w)-min(pi_t_w);
if score_span==0
    phi=zeros(n,1);
else
    phi(1:n)=((pi_t_w-min(pi_t_w))./score_span);
end
%%
AS=phi;
end
