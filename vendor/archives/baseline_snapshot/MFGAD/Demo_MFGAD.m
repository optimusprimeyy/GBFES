format short
data_nameori='Example';
data_name='Example';

eval(['load ' data_nameori ';']);

Dataori=Example;

trandata=Dataori;
trandata(:,2:3)=normalize(trandata(:,2:3),'range');
lam=1;

out_factors=MFGAD(trandata(:,1:end-1),lam)
out_factors_v1=MFGAD_v1(trandata(:,1:end-1),lam)