/* Standalone inference primitive. Input is raw globals, masks, and body priors.
 * Reset at every episode/gap boundary. No allocation or external imports. */
#include <math.h>
#include <stdint.h>
#include "residual_weights.h"
static float raw[F], fm[F], priors[12], pm[4], result[3], state[H];
static float input_buffer[2*F+48], a[3*H], b[3*H];
#if KIND_SET
static float track_data[60*D], track_mask_data[60];
float *tracks(void){return track_data;} float *track_mask(void){return track_mask_data;}
#endif
float *features(void){return raw;} float *feature_mask(void){return fm;}
float *prior_values(void){return priors;} float *prior_mask(void){return pm;}
float *output(void){return result;} float *hidden(void){return state;}
#if KIND_TCN
static float hist1[2][H], hist2[4][H], taps[3*H], intermediate[H];
#endif
void reset(void){for(int i=0;i<H;i++) state[i]=0;
#if KIND_TCN
 for(int i=0;i<2;i++)for(int j=0;j<H;j++)hist1[i][j]=0;
 for(int i=0;i<4;i++)for(int j=0;j<H;j++)hist2[i][j]=0;
#endif
}
static void linear(const float *x,float *y,const float *w,const float *bias,int ni,int no){
 for(int i=0;i<no;i++){float v=bias[i]; for(int j=0;j<ni;j++)v+=w[i*ni+j]*x[j]; y[i]=v;}
}
void infer(void){
 for(int i=0;i<F;i++) input_buffer[i]=fm[i]>0?(raw[i]-mean[i])*inv_std[i]:0;
#if KIND_GRU || KIND_TCN || KIND_SET
 for(int i=0;i<F;i++) input_buffer[F+i]=fm[i];
 const int offset=2*F;
#else
 const int offset=F;
#endif
 for(int i=0;i<12;i++)input_buffer[offset+i]=priors[i]*pm[i/3];
 for(int i=0;i<4;i++)input_buffer[offset+12+i]=pm[i];
#if KIND_GRU
 linear(input_buffer,a,w_input,b_input,2*F+16,H);
 for(int i=0;i<H;i++)if(a[i]<0)a[i]=0;
 linear(a,b,w_ih,b_ih,H,3*H); linear(state,a,w_hh,b_hh,H,3*H);
 for(int i=0;i<H;i++){
  float r=1.f/(1.f+expf(-(b[i]+a[i]))), z=1.f/(1.f+expf(-(b[H+i]+a[H+i])));
  float n=tanhf(b[2*H+i]+r*a[2*H+i]); state[i]=(1.f-z)*n+z*state[i];
 }
 linear(state,result,w_head,b_head,H,3);
#elif KIND_SET
 for(int i=0;i<32;i++)input_buffer[2*F+16+i]=0;
 int count=0;
 for(int t=0;t<60 && count<16;t++)if(track_mask_data[t]>0){
  linear(track_data+t*D,a,w_track0,b_track0,D,16);for(int i=0;i<16;i++)if(a[i]<0)a[i]=0;
  linear(a,b,w_track2,b_track2,16,16);for(int i=0;i<16;i++){float v=b[i]>0?b[i]:0; input_buffer[2*F+16+i]+=v; if(v>input_buffer[2*F+32+i])input_buffer[2*F+32+i]=v;}count++;
 }
 if(count)for(int i=0;i<16;i++)input_buffer[2*F+16+i]/=count;
 linear(input_buffer,a,w_head0,b_head0,2*F+48,H);for(int i=0;i<H;i++)if(a[i]<0)a[i]=0;
 linear(a,b,w_head2,b_head2,H,H);for(int i=0;i<H;i++)if(b[i]<0)b[i]=0;
 linear(b,result,w_head4,b_head4,H,3);
#elif KIND_TCN
 linear(input_buffer,a,w_input,b_input,2*F+16,H);
 for(int i=0;i<H;i++){if(a[i]<0)a[i]=0;taps[i]=a[i];taps[H+i]=hist1[0][i];taps[2*H+i]=hist1[1][i];}
 linear(taps,b,w_conv1,b_conv1,3*H,H);
 for(int i=0;i<H;i++){intermediate[i]=a[i]+(b[i]>0?b[i]:0);hist1[1][i]=hist1[0][i];hist1[0][i]=a[i];taps[i]=intermediate[i];taps[H+i]=hist2[1][i];taps[2*H+i]=hist2[3][i];}
 linear(taps,b,w_conv2,b_conv2,3*H,H);
 for(int i=0;i<H;i++){for(int j=3;j>0;j--)hist2[j][i]=hist2[j-1][i];hist2[0][i]=intermediate[i];a[i]=intermediate[i]+(b[i]>0?b[i]:0);}
 linear(a,result,w_head,b_head,H,3);
#else
 linear(input_buffer,a,w_0,b_0,F+16,H); for(int i=0;i<H;i++)if(a[i]<0)a[i]=0;
 linear(a,b,w_2,b_2,H,H); for(int i=0;i<H;i++)if(b[i]<0)b[i]=0;
 linear(b,result,w_4,b_4,H,3);
#endif
#if HAS_CAP
 float norm=0;
 for(int i=0;i<3;i++){result[i]=CAP*tanhf(result[i]);norm+=result[i]*result[i];}
 norm=sqrtf(norm); if(norm>CAP)for(int i=0;i<3;i++)result[i]*=CAP/norm;
#endif
}
