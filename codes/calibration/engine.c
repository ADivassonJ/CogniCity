// One replication of the mode choice: households sharing cars, random order of members, piecewise-linear rule
#include <stdint.h>
static inline uint64_t nx(uint64_t*s){uint64_t z=(*s+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
static inline double U(uint64_t*s){return (nx(s)>>11)*(1.0/9007199254740992.0);}
// fam0[nf+1] -> members; op0[nm+1] -> options; t: 0 walk, 1 public transport, 2 car; vid: household car
void run(int nf,const int*fam0,const int*op0,const int*arch,const int8_t*t,const int*vid,const double*sd,const int*nr,const double*thr,uint64_t seed,int*choice){
 for(int f=0;f<nf;f++){int a=fam0[f],n=fam0[f+1]-a;int o[64];uint64_t used=0;
  for(int i=0;i<n;i++)o[i]=a+i;
  for(int i=n-1;i>0;i--){int j=(int)(U(&seed)*(i+1));int q=o[i];o[i]=o[j];o[j]=q;}
  for(int i=0;i<n;i++){int m=o[i];double S=0;int N=0,w=-1,p=-1,c=-1;
   for(int k=op0[m];k<op0[m+1];k++){ if(t[k]==2&&(used>>vid[k]&1))continue; S+=sd[k];N+=nr[k]; if(t[k]==0)w=k;else if(t[k]==1)p=k;else if(c<0)c=k;}
   double d=S/N;const double*T=thr+3*arch[m];double pw=0,pp=0;
   if(d<=T[0])pw=1;else if(d<T[1]){double x=(d-T[0])/(T[1]-T[0]);pw=1-x;pp=x;}else if(d<T[2])pp=1-(d-T[1])/(T[2]-T[1]);
   double u=U(&seed);int r=u<pw?w:u<pw+pp?p:(c>=0?c:p); if(t[r]==2)used|=1ULL<<vid[r]; choice[m]=r;}
 }}
