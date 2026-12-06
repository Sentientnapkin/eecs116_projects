#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float halfval(uint16_t h) {
    uint32_t sign=((uint32_t)h&0x8000u)<<16, e=(h>>10)&31u, m=h&1023u, bits;
    if(e==0) { if(!m) bits=sign; else { int sh=0; while((m&1024u)==0){m<<=1;sh++;} m&=1023u; bits=sign|((uint32_t)(113-sh)<<23)|(m<<13); } }
    else if(e==31) bits=sign|0x7f800000u|(m<<13); else bits=sign|((e+112u)<<23)|(m<<13);
    float x; memcpy(&x,&bits,4); return x;
}

static int query(const unsigned char *blob,int frame,double u640,double v480,double *out) {
    if(frame<0||frame>=1200||!isfinite(u640)||!isfinite(v480)) return 1;
    double u=u640,v=v480; /* runtime feature coordinates and K are already 320x240 */
    if(u<0||v<0||u>=319||v>=239) return 1;
    int x=(int)floor(u),y=(int)floor(v); double a=u-x,b=v-y;
    size_t base=((size_t)frame*240u+(size_t)y)*320u+(size_t)x;
    double q[4];
    for(int i=0;i<4;i++){size_t k=(i>=2?320u:0u)+(i&1);uint16_t h=blob[2*(base+k)]|((uint16_t)blob[2*(base+k)+1]<<8);q[i]=halfval(h);if(!isfinite(q[i])||q[i]<=0)return 2;}
    double mn=fmin(fmin(q[0],q[1]),fmin(q[2],q[3])),mx=fmax(fmax(q[0],q[1]),fmax(q[2],q[3]));
    double s[4]={q[0],q[1],q[2],q[3]};for(int i=0;i<4;i++)for(int j=i+1;j<4;j++)if(s[j]<s[i]){double t=s[i];s[i]=s[j];s[j]=t;}
    double med=(s[1]+s[2])*.5;if(mx-mn>fmax(.03,.01*med))return 3;
    *out=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3];return 0;
}

int main(int argc,char **argv){
    if(argc!=3)return 2;FILE *f=fopen(argv[1],"rb");if(!f)return 3;size_t n=1200u*240u*320u*2u;unsigned char *blob=malloc(n);if(!blob)return 4;if(fread(blob,1,n,f)!=n)return 5;fclose(f);
    f=fopen(argv[2],"r");if(!f)return 6;int fr;double u,v,z;while(fscanf(f,"%d,%lf,%lf",&fr,&u,&v)==3){int r=query(blob,fr,u,v,&z);if(r==0)printf("%d,%.17g\n",r,z);else printf("%d,nan\n",r);}fclose(f);free(blob);return 0;
}
