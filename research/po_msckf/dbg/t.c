#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define IMG_W 640
#define IMG_H 480
static uint8_t pyr[2][2][IMG_W*IMG_H];
static double cx=319.5,cy=239.5,fx=180,fy=180; static int frame_no=3; static double f1_sf=0.5;
#define MHL 1
#define MHS_DUMP 1
#include "../trackb/c/mhs_dump.c"
int main(){ FILE*f=fopen("dbg/half.raw","rb"); fread(pyr[0][1],1,320*240,f); fclose(f); mhx_step(0); return 0;}
