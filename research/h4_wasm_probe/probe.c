/* H4 probe: dummy-weight forward pass (implicit-GEMM layers, SIMD128), FP32 or INT8, run on keyframes; constant pose out.
   Build flags: -DSHAPE_HDR="hdr/x.h" -DBLOB="blobs/x.bin" -DINT8=0/1 -DSTRIDE=s [-DSLICE=1] -msimd128 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wasm_simd128.h>
#include "viobench_abi.h"
#include SHAPE_HDR
#ifndef STRIDE
#define STRIDE 10
#endif
#ifndef SLICE
#define SLICE 0
#endif
#define TM 32
#ifndef RELAXED
#define RELAXED 0
#endif
#if RELAXED
#define MADD(acc,x,w) wasm_f32x4_relaxed_madd(x,w,acc)
#else
#define MADD(acc,x,w) wasm_f32x4_add(acc,wasm_f32x4_mul(x,w))
#endif
__asm__(".section .rodata.blob,\"\",@\n.balign 16\n.globl blob\nblob:\n.incbin \"" BLOB "\"\n.text\n");
extern const uint8_t blob[];
#define SRCN (1<<20)
static float SRCF[SRCN] __attribute__((aligned(16)));
static int8_t SRC8[SRCN*2] __attribute__((aligned(16)));
static float OUTF[MAXMN+64] __attribute__((aligned(16)));
static int8_t OUT8[MAXMN+64] __attribute__((aligned(16)));
static float ATF[TM*MAXK] __attribute__((aligned(16)));
static int8_t AT8[TM*MAXK] __attribute__((aligned(16)));
static float g_sink; static int frame_no;

static void fill(void){ uint32_t s=12345; for(int i=0;i<SRCN;i++){ s=s*1664525u+1013904223u; SRCF[i]=((int)(s>>20)-2048)*(1.f/4096); SRC8[i]=(int8_t)(s>>24); SRC8[i+SRCN]=(int8_t)(s>>16);} }

static void gemm_f32(int M,int N,int K,int conv,const float*W,const float*B,int mt){
  int m0=mt*TM, rows=M-m0<TM?M-m0:TM;
  const float*A; 
  if(conv){ size_t off=((size_t)m0*K)%(SRCN-TM*K-16)&~3ul; const v128_t*s=(const v128_t*)(SRCF+off); v128_t*d=(v128_t*)ATF; int nv=rows*K/4; for(int i=0;i<nv;i++) d[i]=s[i]; A=ATF; }
  else A=SRCF+(((size_t)m0*K)%(SRCN-TM*K-16)&~3ul);
  for(int m=0;m<rows;m+=4){
    for(int n=0;n<N;n+=8){
      v128_t a00=wasm_f32x4_const_splat(0),a01=a00,a10=a00,a11=a00,a20=a00,a21=a00,a30=a00,a31=a00;
      const float*w=W+n; const float*r0=A+(size_t)m*K,*r1=r0+K,*r2=r1+K,*r3=r2+K;
      for(int k=0;k<K;k++){
        v128_t w0=wasm_v128_load(w),w1=wasm_v128_load(w+4); w+=N;
        v128_t x0=wasm_v128_load32_splat(r0+k),x1=wasm_v128_load32_splat(r1+k),x2=wasm_v128_load32_splat(r2+k),x3=wasm_v128_load32_splat(r3+k);
        a00=MADD(a00,x0,w0); a01=MADD(a01,x0,w1);
        a10=MADD(a10,x1,w0); a11=MADD(a11,x1,w1);
        a20=MADD(a20,x2,w0); a21=MADD(a21,x2,w1);
        a30=MADD(a30,x3,w0); a31=MADD(a31,x3,w1);
      }
      v128_t z=wasm_f32x4_const_splat(0); float*o=OUTF+(size_t)(m0+m)*N+n;
      wasm_v128_store(o,wasm_f32x4_max(a00,z)); wasm_v128_store(o+4,wasm_f32x4_max(a01,z)); o+=N;
      wasm_v128_store(o,wasm_f32x4_max(a10,z)); wasm_v128_store(o+4,wasm_f32x4_max(a11,z)); o+=N;
      wasm_v128_store(o,wasm_f32x4_max(a20,z)); wasm_v128_store(o+4,wasm_f32x4_max(a21,z)); o+=N;
      wasm_v128_store(o,wasm_f32x4_max(a30,z)); wasm_v128_store(o+4,wasm_f32x4_max(a31,z));
    }
  }
}
static inline v128_t hsum4(v128_t a,v128_t b,v128_t c,v128_t d){
  v128_t p=wasm_i32x4_add(wasm_i32x4_shuffle(a,b,0,1,4,5),wasm_i32x4_shuffle(a,b,2,3,6,7));
  v128_t q=wasm_i32x4_add(wasm_i32x4_shuffle(c,d,0,1,4,5),wasm_i32x4_shuffle(c,d,2,3,6,7));
  return wasm_i32x4_add(wasm_i32x4_shuffle(p,q,0,2,4,6),wasm_i32x4_shuffle(p,q,1,3,5,7)); }
static void gemm_i8(int M,int N,int K,int conv,const int8_t*W,int mt){
  int m0=mt*TM, rows=M-m0<TM?M-m0:TM;
  const int8_t*A;
  if(conv){ size_t off=((size_t)m0*K)%(SRCN-TM*K-16)&~15ul; const v128_t*s=(const v128_t*)(SRC8+off); v128_t*d=(v128_t*)AT8; int nv=rows*K/16; for(int i=0;i<nv;i++) d[i]=s[i]; A=AT8; }
  else A=SRC8+(((size_t)m0*K)%(SRCN-TM*K-16)&~15ul);
  for(int m=0;m<rows;m+=2){
    const int8_t*r0=A+(size_t)m*K,*r1=r0+K;
    for(int n=0;n<N;n+=4){
      const int8_t*w0=W+(size_t)n*K,*w1=w0+K,*w2=w1+K,*w3=w2+K;
      v128_t z=wasm_i32x4_const_splat(0),c00=z,c01=z,c02=z,c03=z,c10=z,c11=z,c12=z,c13=z;
      for(int k=0;k<K;k+=16){
        v128_t a0l=wasm_i16x8_load8x8(r0+k),a0h=wasm_i16x8_load8x8(r0+k+8),a1l=wasm_i16x8_load8x8(r1+k),a1h=wasm_i16x8_load8x8(r1+k+8);
        v128_t wl=wasm_i16x8_load8x8(w0+k),wh=wasm_i16x8_load8x8(w0+k+8);
        c00=wasm_i32x4_add(c00,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a0l,wl),wasm_i32x4_dot_i16x8(a0h,wh)));
        c10=wasm_i32x4_add(c10,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1l,wl),wasm_i32x4_dot_i16x8(a1h,wh)));
        wl=wasm_i16x8_load8x8(w1+k);wh=wasm_i16x8_load8x8(w1+k+8);
        c01=wasm_i32x4_add(c01,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a0l,wl),wasm_i32x4_dot_i16x8(a0h,wh)));
        c11=wasm_i32x4_add(c11,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1l,wl),wasm_i32x4_dot_i16x8(a1h,wh)));
        wl=wasm_i16x8_load8x8(w2+k);wh=wasm_i16x8_load8x8(w2+k+8);
        c02=wasm_i32x4_add(c02,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a0l,wl),wasm_i32x4_dot_i16x8(a0h,wh)));
        c12=wasm_i32x4_add(c12,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1l,wl),wasm_i32x4_dot_i16x8(a1h,wh)));
        wl=wasm_i16x8_load8x8(w3+k);wh=wasm_i16x8_load8x8(w3+k+8);
        c03=wasm_i32x4_add(c03,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a0l,wl),wasm_i32x4_dot_i16x8(a0h,wh)));
        c13=wasm_i32x4_add(c13,wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1l,wl),wasm_i32x4_dot_i16x8(a1h,wh)));
      }
      /* requant: >>8, saturate to int8, relu-ish via narrow, store 4 bytes */
      v128_t s0=wasm_i32x4_shr(hsum4(c00,c01,c02,c03),8),s1=wasm_i32x4_shr(hsum4(c10,c11,c12,c13),8);
      v128_t n0=wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(s0,s0),z), n1=wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(s1,s1),z);
      wasm_v128_store32_lane(OUT8+(size_t)(m0+m)*N+n,n0,0); wasm_v128_store32_lane(OUT8+(size_t)(m0+m+1)*N+n,n1,0);
    }
  }
}
#if RELAXED
static void gemm_i8r(int M,int N,int K,int conv,const int8_t*W,int mt){
  int m0=mt*TM, rows=M-m0<TM?M-m0:TM; const int8_t*A;
  if(conv){ size_t off=((size_t)m0*K)%(SRCN-TM*K-16)&~15ul; const v128_t*s=(const v128_t*)(SRC8+off); v128_t*d=(v128_t*)AT8; int nv=rows*K/16; for(int i=0;i<nv;i++) d[i]=s[i]; A=AT8; }
  else A=SRC8+(((size_t)m0*K)%(SRCN-TM*K-16)&~15ul);
  v128_t z=wasm_i32x4_const_splat(0);
  for(int m=0;m<rows;m+=2){ const int8_t*r0=A+(size_t)m*K,*r1=r0+K;
    for(int n=0;n<N;n+=4){ const int8_t*w0=W+(size_t)n*K,*w1=w0+K,*w2=w1+K,*w3=w2+K;
      v128_t c00=z,c01=z,c02=z,c03=z,c10=z,c11=z,c12=z,c13=z;
      for(int k=0;k<K;k+=16){ v128_t a0=wasm_v128_load(r0+k),a1=wasm_v128_load(r1+k),x;
        x=wasm_v128_load(w0+k); c00=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a0,c00); c10=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a1,c10);
        x=wasm_v128_load(w1+k); c01=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a0,c01); c11=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a1,c11);
        x=wasm_v128_load(w2+k); c02=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a0,c02); c12=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a1,c12);
        x=wasm_v128_load(w3+k); c03=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a0,c03); c13=wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,a1,c13); }
      v128_t s0=wasm_i32x4_shr(hsum4(c00,c01,c02,c03),8),s1=wasm_i32x4_shr(hsum4(c10,c11,c12,c13),8);
      v128_t n0=wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(s0,s0),z), n1=wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(s1,s1),z);
      wasm_v128_store32_lane(OUT8+(size_t)(m0+m)*N+n,n0,0); wasm_v128_store32_lane(OUT8+(size_t)(m0+m+1)*N+n,n1,0); } } }
#endif
static void ew(long n,int c,int u){ /* unit u = 4096 elems chunk */
  long lo=(long)u*4096, hi=lo+4096>n?n:lo+4096; float*p=SRCF+(lo&(SRCN-1)&~3L); long cnt=hi-lo; if(lo%SRCN+cnt>SRCN) cnt=SRCN-lo%SRCN;
  v128_t k1=wasm_f32x4_const_splat(1.0001f),k2=wasm_f32x4_const_splat(0.0003f);
  for(long i=0;i<cnt;i+=4){ v128_t v=wasm_v128_load(p+i); for(int j=0;j<c;j++) v=wasm_f32x4_add(wasm_f32x4_mul(v,k1),k2); wasm_v128_store(p+i,v); }
}
static void dwconv(int M,int C,int KK,const void*W,int u){
  int lo=u*256,hi=lo+256>M?M:lo+256;
#if INT8
  const int8_t*w=(const int8_t*)W;
  for(int p=lo;p<hi;p++) for(int c=0;c<C;c+=8){ v128_t acc=wasm_i16x8_const_splat(0);
    for(int t=0;t<KK;t++){ v128_t a=wasm_i16x8_load8x8(SRC8+(((size_t)(p+t)*C+c)&(SRCN-1)&~7)), ww=wasm_i16x8_load8x8(w+t*C+c); acc=wasm_i16x8_add(acc,wasm_i16x8_mul(a,ww)); }
    wasm_v128_store64_lane(OUT8+((size_t)p*C+c)%MAXMN,wasm_i8x16_narrow_i16x8(acc,acc),0); }
#else
  const float*w=(const float*)W;
  for(int p=lo;p<hi;p++) for(int c=0;c<C;c+=4){ v128_t acc=wasm_f32x4_const_splat(0);
    for(int t=0;t<KK;t++) acc=wasm_f32x4_add(acc,wasm_f32x4_mul(wasm_v128_load(SRCF+(((size_t)(p+t)*C+c)&(SRCN-1)&~3)),wasm_v128_load(w+t*C+c)));
    wasm_v128_store(OUTF+((size_t)p*C+c)%MAXMN,acc); }
#endif
}
static int units_of(const int*l){ switch(l[0]){case 0:case 1:return ((l[1]+TM-1)/TM)*l[4]; case 2:return (l[1]+4095)/4096*l[4]; default:return (l[1]+255)/256;} }
static double ucost(const int*l,int u){ switch(l[0]){case 0:case 1:{int mtn=(l[1]+TM-1)/TM,mt=u%mtn,rows=l[1]-mt*TM<TM?l[1]-mt*TM:TM; return (double)rows*l[2]*l[3];}
  case 2:return 4096.0*l[4]*0.5; default:return 256.0*l[2]*l[3]*0.5;} }
static void run_unit(const int*l,int u){
  switch(l[0]){
  case 0: case 1: { int mtn=(l[1]+TM-1)/TM; int mt=u%mtn;
#if INT8
    const int8_t*W=l[0]==0?(const int8_t*)blob+l[6]:SRC8+SRCN; 
#if RELAXED
    gemm_i8r(l[1],l[2],l[3],l[5],W,mt);
#else
    gemm_i8(l[1],l[2],l[3],l[5],W,mt);
#endif

#else
    const float*W=l[0]==0?(const float*)blob+l[6]:SRCF+(SRCN>>1); gemm_f32(l[1],l[2],l[3],l[5],W,0,mt);
#endif
    break; }
  case 2: ew(l[1],l[4],u%((l[1]+4095)/4096)); break;
  default:
#if INT8
    dwconv(l[1],l[2],l[3],(const int8_t*)blob+l[6],u);
#else
    dwconv(l[1],l[2],l[3],(const float*)blob+l[6]*1ul,u);
#endif
  } }
static double total_cost;
/* run units whose cumulative-cost start lies in [lo,hi) (fractions of total cost) */
static void run_frac(double flo,double fhi){
  double c=0,lo=flo*total_cost,hi=fhi*total_cost;
  for(int i=0;i<NLAYERS;i++){ const int*l=LAYERS[i]; int nu=units_of(l);
    for(int u=0;u<nu;u++){ if(c>=hi) return; if(c>=lo) run_unit(l,u); c+=ucost(l,u); } } }
static void count_cost(void){ double c=0; for(int i=0;i<NLAYERS;i++){ const int*l=LAYERS[i]; int nu=units_of(l); for(int u=0;u<nu;u++) c+=ucost(l,u);} total_cost=c*1.0000001; }
int32_t abi_version(void){return VIOBENCH_ABI_VERSION;}
void*alloc(uint32_t s){return malloc(s?s:1);}
int32_t init(const char*j,uint32_t n){(void)j;(void)n; fill(); count_cost(); frame_no=0; return VIOBENCH_STATUS_OK;}
int32_t step(double t,const uint8_t*frame,const double*imu,int32_t n,double*out){
  (void)t;(void)imu;(void)n; int ph=frame_no%STRIDE;
#if SLICE
  run_frac((double)ph/STRIDE,(double)(ph+1)/STRIDE);
#else
  if(ph==0) run_frac(0,1.0);
#endif
  frame_no++; volatile float sk=SRCF[(frame_no*7)&1023]+OUTF[3]+OUT8[3]+frame[0]; g_sink+=sk;
  for(int i=0;i<13;i++) out[i]=0; out[6]=1; return VIOBENCH_STATUS_OK; }
