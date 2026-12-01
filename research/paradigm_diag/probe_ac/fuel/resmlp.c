#include <math.h>
#ifndef DIN
#define DIN 1206
#endif
#ifndef WID
#define WID 384
#endif
#define NB 4
static float x[DIN], h[WID], t[WID], u[WID], w[DIN*WID+WID+NB*2*(WID*WID+WID)+WID*12+12+8*WID], out[12];
float *wp(void){return w;} float *xp(void){return x;} float *op(void){return out;}
static int off;
static void lin(const float *in,float *o,int ni,int no){const float *p=w+off; off+=ni*no+no; for(int i=0;i<no;i++){float s=p[ni*no+i];for(int j=0;j<ni;j++)s+=p[i*ni+j]*in[j];o[i]=s;}}
static void ln(const float *in,float *o){float m=0,v=0;for(int i=0;i<WID;i++)m+=in[i];m/=WID;for(int i=0;i<WID;i++){float d=in[i]-m;v+=d*d;}float r=1.f/sqrtf(v/WID+1e-5f);for(int i=0;i<WID;i++)o[i]=(in[i]-m)*r;}
static float gelu(float v){return 0.5f*v*(1.f+tanhf(0.79788456f*(v+0.044715f*v*v*v)));}
void run(void){off=0;lin(x,h,DIN,WID);for(int b=0;b<NB;b++){ln(h,t);lin(t,u,WID,WID);for(int i=0;i<WID;i++)u[i]=gelu(u[i]);lin(u,t,WID,WID);for(int i=0;i<WID;i++)h[i]+=t[i];}ln(h,t);lin(t,out,WID,12);}
