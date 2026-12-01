/* Standalone NCHW float32 inference, batch 1. Input and output are static. */
#include <math.h>
#include <string.h>
#include "weights.h"
#define MAX (112*96*128)
static float input[3*96*128], output[48*64];
static float e0[16*96*128], e1[32*48*64], e2[48*24*32];
static float a[MAX], b[MAX], d[MAX];
float *depth_input(void) { return input; }
float *depth_output(void) { return output; }
static void conv(const float *x, float *y, int ci, int co, int h, int w, const float *wt) {
 int n=h*w; memset(y,0,(unsigned long)co*n*sizeof(float));
 for(int o=0;o<co;o++) for(int c=0;c<ci;c++) for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
  float v=wt[((o*ci+c)*3+ky)*3+kx];
  int ya=ky==0?1:0, yb=ky==2?h-1:h, xa=kx==0?1:0, xb=kx==2?w-1:w;
  const float *xp=x+c*n; float *yp=y+o*n;
  for(int yy=ya;yy<yb;yy++) for(int xx=xa;xx<xb;xx++) yp[yy*w+xx]+=v*xp[(yy+ky-1)*w+xx+kx-1];
 }
}
static void norm(float *x,int c,int h,int w,const float *scale,const float *bias) {
 int n=h*w, g=c/4, z=g*n;
 for(int q=0;q<4;q++) {float *p=x+q*z; double sum=0, ss=0;
  for(int i=0;i<z;i++) sum+=p[i]; double mean=sum/z;
  for(int i=0;i<z;i++) {double d=p[i]-mean; ss+=d*d;}
  float inv=1.0f/sqrtf((float)(ss/z)+1e-5f);
  for(int j=0;j<g;j++) for(int i=0;i<n;i++) {int k=j*n+i; float v=(p[k]-(float)mean)*inv*scale[q*g+j]+bias[q*g+j]; p[k]=v/(1.0f+expf(-v));}
 }
}
#define BLOCK(X,Y,CI,CO,H,W,N) do {conv(X,b,CI,CO,H,W,N##_net_0_weight); norm(b,CO,H,W,N##_net_1_weight,N##_net_1_bias); conv(b,Y,CO,CO,H,W,N##_net_3_weight); norm(Y,CO,H,W,N##_net_4_weight,N##_net_4_bias);} while(0)
static void pool(const float *x,float *y,int c,int h,int w) {int n=h*w, m=n/4; for(int k=0;k<c;k++) for(int i=0;i<h/2;i++) for(int j=0;j<w/2;j++){int t=2*i*w+2*j; y[k*m+i*w/2+j]=(x[k*n+t]+x[k*n+t+1]+x[k*n+t+w]+x[k*n+t+w+1])*0.25f;}}
static void upcat(const float *x,const float *skip,float *y,int c,int s,int h,int w) {int oh=h*2,ow=w*2; for(int k=0;k<c;k++) for(int i=0;i<oh;i++) for(int j=0;j<ow;j++){int y0=(i-1)/2, x0=(j-1)/2; if(i==0)y0=0;if(j==0)x0=0; int y1=y0+1<h?y0+1:y0,x1=x0+1<w?x0+1:x0; float fy=i==0?0:(i%2?0.25f:0.75f),fx=j==0?0:(j%2?0.25f:0.75f); const float *p=x+k*h*w; y[k*oh*ow+i*ow+j]=(p[y0*w+x0]*(1-fx)+p[y0*w+x1]*fx)*(1-fy)+(p[y1*w+x0]*(1-fx)+p[y1*w+x1]*fx)*fy;} memcpy(y+c*oh*ow,skip,(unsigned long)s*oh*ow*sizeof(float));}
void depth_infer(void) {
 BLOCK(input,e0,3,16,96,128,enc0); pool(e0,a,16,96,128);
 BLOCK(a,e1,16,32,48,64,enc1); pool(e1,a,32,48,64);
 BLOCK(a,e2,32,48,24,32,enc2); pool(e2,a,48,24,32);
 /* use separate output from convolution scratch */
 BLOCK(a,d,48,64,12,16,mid);
 upcat(d,e2,a,64,48,12,16); BLOCK(a,d,112,48,24,32,dec2);
 upcat(d,e1,a,48,32,24,32); BLOCK(a,d,80,32,48,64,dec1);
 upcat(d,e0,a,32,16,48,64); BLOCK(a,d,48,16,96,128,dec0);
 pool(d,a,16,96,128);
 for(int i=0;i<48*64;i++) { float z=out_bias[0]; for(int c=0;c<16;c++) z+=out_weight[c]*a[c*48*64+i]; output[i]=-2.302585093f+6.907755279f/(1.0f+expf(-z)); }
}
