#include <math.h>
#include <stdint.h>
#ifndef F
#define F 40
#endif
#define G (2*F+16)
#define D 12
static float w[30000], x[256], tr[60][D], mask[60], h[64], out[256], a[256], b[256], pool[16];
static float images[2][32*32], im1[4*16*16], im2[8*8*8], im3[8*4*4];
float *prep_output(void){return a;} float *weights(void){return w;} float *input(void){return x;} float *tracks(void){return &tr[0][0];} float *masks(void){return mask;} float *hidden(void){return h;} float *output(void){return out;} float *image(void){return &images[0][0];}
static int off;
static void linear(const float *in,float *o,int ni,int no,int relu){const float *p=w+off; off += ni*no+no; for(int i=0;i<no;i++){float s=p[ni*no+i];for(int j=0;j<ni;j++)s+=p[i*ni+j]*in[j];o[i]=relu && s<0?0:s;}}
void prep(void){for(int i=0;i<F;i++){a[i]=x[i]*x[F+i];a[F+i]=x[F+i];}for(int i=0;i<12;i++)a[2*F+i]=x[2*F+i]*x[2*F+12+i/3];for(int i=0;i<4;i++)a[2*F+12+i]=x[2*F+12+i];}
void dense(void){off=0;linear(x,a,F+16,64,1);linear(a,b,64,64,1);linear(b,out,64,3,0);for(int i=0;i<3;i++)out[i]=0.25f*tanhf(out[i]);}
void set(int n){off=0;for(int k=0;k<16;k++)pool[k]=0;float count=0;for(int i=0;i<n;i++){if(mask[i]>0){off=0;linear(tr[i],a,D,16,1);linear(a,b,16,16,1);for(int k=0;k<16;k++)pool[k]+=b[k];count++;}}if(count<1)count=1;for(int k=0;k<16;k++)x[G+k]=pool[k]/count;off=D*16+16+16*16+16;linear(x,a,G+16,32,1);linear(a,b,32,32,1);linear(b,out,32,3,0);}
void gru(void){off=0;linear(x,a,G,32,1);linear(a,b,32,96,0);linear(h,out,32,96,0);for(int i=0;i<32;i++){float r=1/(1+expf(-(b[i]+out[i]))),z=1/(1+expf(-(b[32+i]+out[32+i])));float n=tanhf(b[64+i]+r*out[64+i]);h[i]=(1-z)*n+z*h[i];}linear(h,out,32,3,0);}
static void conv(const float *in,float *o,int ci,int co,int sz,int k){int os=(sz+1)/2,pad=k/2;const float *p=w+off;off+=co*ci*k*k+co;for(int c=0;c<co;c++)for(int y=0;y<os;y++)for(int x0=0;x0<os;x0++){float s=p[co*ci*k*k+c];for(int d=0;d<ci;d++)for(int ky=0;ky<k;ky++)for(int kx=0;kx<k;kx++){int yy=y*2+ky-pad,xx=x0*2+kx-pad;if(yy>=0&&yy<sz&&xx>=0&&xx<sz)s+=in[(d*sz+yy)*sz+xx]*p[((c*ci+d)*k+ky)*k+kx];}o[(c*os+y)*os+x0]=s>0?s:0;}}
void image_model(void){for(int f=0;f<2;f++){off=0;conv(images[f],im1,1,4,32,5);conv(im1,im2,4,8,16,3);conv(im2,im3,8,8,8,3);for(int c=0;c<8;c++)for(int y=0;y<2;y++)for(int xx=0;xx<2;xx++){float s=0;for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)s+=im3[c*16+(y*2+dy)*4+xx*2+dx];x[G+f*32+c*4+y*2+xx]=s*.25f;}}linear(x,a,G+64,32,1);linear(a,out,32,3,0);}
void mixture(int axis){off=0;linear(x,a,F+16,48,1);linear(a,b,48,48,1);int m=axis?12:4;linear(b,out,48,m+3,0);for(int j=0;j<(axis?3:1);j++){float denom=0, v[4];for(int i=0;i<4;i++){v[i]=x[F+12+i]>0?expf(out[axis?3*i+j:i]):0;denom+=v[i];}for(int i=0;i<4;i++)v[i]/=denom;for(int k=0;k<3;k++)if(!axis||k==j){float s=-x[F+k];for(int i=0;i<4;i++)s+=v[i]*x[F+3*i+k];a[k]=s+0.05f*tanhf(out[m+k]);}}for(int k=0;k<3;k++)out[k]=a[k];}
void adaptation(void){off=0;linear(x,a,F+16,48,1);linear(a,b,48,48,1);linear(b,out,48,1,0);out[0]=.5f+1.5f/(1+expf(-(out[0]-0.69314718f)));}
/* One causal kernel-3 convolution on a caller-maintained 3x32 history. */
void temporal_conv(void){off=0;linear(x,out,96,32,1);}
