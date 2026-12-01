#include <math.h>
#include "epoch74.h"
#include "epoch74_weights.h"
static float image[5*48*64], aux[19], result[3];
static float b1[24*24*32], b2[48*12*16], b3[48*6*8], b4[48*6*8];
float *epoch74_input(void) { return image; }
float *epoch74_aux(void) { return aux; }
float *epoch74_output(void) { return result; }
static float silu(float x) { return x/(1.0f+expf(-x)); }
static void conv(const float *in,float *out,int ci,int co,int h,int w,int k,int stride,const float *weights,const float *bias) {
 int oh=(h+stride-1)/stride,ow=(w+stride-1)/stride,pad=k/2;
 for(int c=0;c<co;c++) for(int y=0;y<oh;y++) for(int x=0;x<ow;x++) {
  float v=bias[c];
  for(int i=0;i<ci;i++) for(int dy=0;dy<k;dy++) {int yy=y*stride+dy-pad; if((unsigned)yy>=(unsigned)h) continue;
   for(int dx=0;dx<k;dx++) {int xx=x*stride+dx-pad; if((unsigned)xx<(unsigned)w) v+=in[(i*h+yy)*w+xx]*weights[((c*ci+i)*k+dy)*k+dx];}}
  out[(c*oh+y)*ow+x]=v;
 }
}
static void norm_silu(float *a,int c,int n,int groups,const float *weight,const float *bias) {
 int size=c*n/groups;
 for(int g=0;g<groups;g++) {
  float mean=0,var=0; float *p=a+g*size;
  for(int j=0;j<size;j++) mean+=p[j]; mean/=size;
  for(int j=0;j<size;j++){float d=p[j]-mean;var+=d*d;} var/=size;
  float inv=1.0f/sqrtf(var+1e-5f);
  for(int j=0;j<size;j++){int ch=g*(c/groups)+j/n;p[j]=silu((p[j]-mean)*inv*weight[ch]+bias[ch]);}
 }
}
static void dense(const float *in,float *out,int ni,int no,const float *w,const float *b,int active) {
 for(int o=0;o<no;o++){float v=b[o];for(int i=0;i<ni;i++)v+=in[i]*w[o*ni+i];out[o]=active?silu(v):v;}
}
void epoch74_infer(void) {
 float cat[48*6*8+19],h1[256],h2[128];
 conv(image,b1,5,24,48,64,5,2,w_image_0_weight,w_image_0_bias); norm_silu(b1,24,24*32,4,w_image_1_weight,w_image_1_bias);
 conv(b1,b2,24,48,24,32,3,2,w_image_3_weight,w_image_3_bias); norm_silu(b2,48,12*16,8,w_image_4_weight,w_image_4_bias);
 conv(b2,b3,48,48,12,16,3,2,w_image_6_weight,w_image_6_bias); norm_silu(b3,48,6*8,8,w_image_7_weight,w_image_7_bias);
 conv(b3,b4,48,48,6,8,3,1,w_image_9_weight,w_image_9_bias);
 for(int i=0;i<48*6*8;i++)cat[i]=silu(b4[i]);for(int i=0;i<19;i++)cat[48*6*8+i]=aux[i];
 dense(cat,h1,48*6*8+19,256,w_head_0_weight,w_head_0_bias,1);dense(h1,h2,256,128,w_head_2_weight,w_head_2_bias,1);dense(h2,result,128,3,w_head_4_weight,w_head_4_bias,0);
}
