import re
s=open('../server_twin/srcs/tav.c').read()
a='static void detect(int which) {'
assert s.count(a)==1
s=s.replace(a,'static void detect_impl(int which) {')
b='    detect_cursor = (detect_cursor + 7) % MAX_TRACKS;\n}\n'
assert s.count(b)==1
dump=r'''
#ifndef F1_DUMP
#define F1_DUMP 0
#endif
#if F1_DUMP
static int f1_k, f1_n0, f1_n1;
static int f1_alive(void){int n=0;for(int i=0;i<MAX_TRACKS;i++)n+=tracks[i].alive;return n;}
#endif
static void detect(int which) {
#if F1_DUMP
    int n1 = f1_alive();
    const uint8_t *I = pyr[which][0];
    int hist[256]={0}, gsum=0, gn=0;
    for (int y=2;y<IMG_H-2;y+=2) for (int x=2;x<IMG_W-2;x+=2){ hist[I[y*IMG_W+x]]++; gsum+=abs(I[y*IMG_W+x+1]-I[y*IMG_W+x-1])+abs(I[(y+1)*IMG_W+x]-I[(y-1)*IMG_W+x]); gn++; }
    int q[3]={0,0,0}, acc=0; const double qs[3]={0.05,0.5,0.95};
    { int qi=0; for(int v=0;v<256&&qi<3;v++){acc+=hist[v]; while(qi<3&&acc>=qs[qi]*gn){q[qi]=v;qi++;}} }
    int cov1000=0,cov100=0,cov300=0; int occ[MAX_TRACKS]={0};
    for(int i=0;i<MAX_TRACKS;i++) if(tracks[i].alive) occ[cell_of(tracks[i].x,tracks[i].y)]=1;
    int free1000=0,freeweak=0,nfree=0;
    for(int c=0;c<MAX_TRACKS;c++){
        int x0=(c%GRID_X)*CELL_W,y0=(c/GRID_X)*CELL_H; double best=0;
        for(int y=y0+1;y<y0+CELL_H;y+=2){ if(y<BORDER||y>=IMG_H-BORDER)continue; for(int x=x0+1;x<x0+CELL_W;x+=2){ if(x<BORDER||x>=IMG_W-BORDER)continue; double sc=corner_score(I,x,y); if(sc>best)best=sc; } }
        if(best>=1000)cov1000++; if(best>=300)cov300++; if(best>=100)cov100++;
        if(!occ[c]){ nfree++; if(best>=1000)free1000++; else if(best>=100)freeweak++; }
    }
    double ps = 0;
#endif
    detect_impl(which);
#if F1_DUMP
    fprintf(stderr,"F1 %d %d %d %d %d %d %d %d %d %d %d %.2f %d %d %d %d %.0f\n", f1_k, f1_n0, n1, f1_alive(), cov1000, cov300, cov100, q[0], q[1], q[2], 0, (double)gsum/gn, line_alive(), nfree, free1000, freeweak, gov_used);
    (void)ps;
#endif
}
'''
s=s.replace(b,b+dump)
c='static void track_all(int prev, int cur, const double *Rwc_now) {'
assert s.count(c)==1
s=s.replace(c,'static void track_all_impl(int prev, int cur, const double *Rwc_now) {')
d='/* at a clone frame: every live track records its position (normalized coordinates) for the newest clone */\nstatic void record_one(int i) {'
assert s.count(d)==1
s=s.replace(d,'''#if F1_DUMP
static int f1_alive(void);
#endif
static void track_all(int prev, int cur, const double *Rwc_now) {
#if F1_DUMP
    f1_k++; f1_n0 = f1_alive();
#endif
    track_all_impl(prev, cur, Rwc_now);
}
'''+d)
# F1_DUMP decl before first use
s=s.replace('static void record_one(int i);','''#ifndef F1_DUMP
#define F1_DUMP 0
#endif
#if F1_DUMP
static int f1_k, f1_n0, f1_n1;
static int f1_alive(void);
#endif
static void record_one(int i);''',1)
s=s.replace('''#ifndef F1_DUMP
#define F1_DUMP 0
#endif
#if F1_DUMP
static int f1_k, f1_n0, f1_n1;
static int f1_alive(void){''','''#if F1_DUMP
static int f1_alive(void){''')
open('srcs/f1d.c','w').write(s)
