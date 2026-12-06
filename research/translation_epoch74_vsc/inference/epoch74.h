#ifndef EPOCH74_H
#define EPOCH74_H
/* Singleton workspace, not reentrant. Planar CHW input, normalized aux/output.
 * 64x48 channels: anchor, warped endpoint, valid mask, ray x, ray y. */
float *epoch74_input(void);
float *epoch74_aux(void);
float *epoch74_output(void);
void epoch74_infer(void);
#endif
