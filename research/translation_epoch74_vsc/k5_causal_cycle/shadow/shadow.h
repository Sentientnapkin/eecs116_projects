/* Diagnostic only. Execute actual production factor then restore the entire
 * estimator nominal state, covariance and clones before continuing playback. */
static int sh_count[2];
static double sh_vel_history[1200][3];
static void sh_record(void) { if(playback_frame>=0 && playback_frame<1200) memcpy(sh_vel_history[playback_frame],vel,sizeof vel); }
static void sh_vec(const char *name,const double *x,int n) {
 fprintf(stderr,"\"%s\":[",name); for(int i=0;i<n;i++) fprintf(stderr,"%s%.12g",i?",":"",x[i]); fprintf(stderr,"],");
}
static void sh_mat(const char *name,const double *x,int n,int stride) {
 fprintf(stderr,"\"%s\":[",name); for(int i=0;i<n;i++) for(int j=0;j<n;j++) fprintf(stderr,"%s%.5g",i||j?",":"",x[i*stride+j]); fprintf(stderr,"],");
}
static void sh_capture(int stage,double t,const Cached *z) {
 int ci=-1, matches=0; for(int i=0;i<nclones;i++) if(clones[i].dt_time==z->start) {ci=i;matches++;}
 fprintf(stderr,"SH_EVENT %d %d %d %.5g\n",stage,playback_frame,matches,t);
 if(matches!=1 || sh_count[stage]>=4 || playback_frame < 100 + 300*sh_count[stage]) return;
 sh_count[stage]++;
 static double savedP[MAXD*MAXD],savedR[9],savedR0[9],savedvk[3],savedv[3],savedp[3],savedbg[3],savedba[3];
 static Clone savedcl[MAX_CLONES+1];
 memcpy(savedP,Pm,sizeof Pm);memcpy(savedR,R,sizeof R);memcpy(savedR0,R0,sizeof R0);memcpy(savedvk,vk_nom,sizeof vk_nom);memcpy(savedv,vel,sizeof vel);memcpy(savedp,pos,sizeof pos);memcpy(savedbg,bg,sizeof bg);memcpy(savedba,ba,sizeof ba);memcpy(savedcl,clones,sizeof clones);
 double prediction[3],wd[3];for(int i=0;i<3;i++) wd[i]=pos[i]-clones[ci].p[i];m3tvec(clones[ci].R,wd,prediction);
 double noise[3]={0.5773502691896258,-0.5773502691896258,0.5773502691896258};double mag=0;for(int i=0;i<3;i++) mag+=(z->pred[i]-prediction[i])*(z->pred[i]-prediction[i]);mag=sqrt(mag);
 for(int arm=0;arm<6;arm++) {
  memcpy(Pm,savedP,sizeof Pm);memcpy(R,savedR,sizeof R);memcpy(R0,savedR0,sizeof R0);memcpy(vk_nom,savedvk,sizeof vk_nom);memcpy(vel,savedv,sizeof vel);memcpy(pos,savedp,sizeof pos);memcpy(bg,savedbg,sizeof bg);memcpy(ba,savedba,sizeof ba);memcpy(clones,savedcl,sizeof clones);
  double cv[3], cvworld[3]; for(int i=0;i<3;i++) cvworld[i]=sh_vel_history[playback_frame-5][i]*(t-z->start); m3tvec(savedcl[ci].R,cvworld,cv);
  double val[3];for(int i=0;i<3;i++) val[i]=arm==0?z->gt[i]:arm==1?z->pred[i]:arm==2?prediction[i]:arm==3?cv[i]:prediction[i]+(arm==4?1:-1)*mag*noise[i];
  dt_queue(z->start,t,val[0],val[1],val[2],0.0064,11.345);dt_apply(t);
  fprintf(stderr,"SH_JSON {\"stage\":%d,\"frame\":%d,\"anchor\":%.5g,\"endpoint\":%.5g,\"arm\":%d,\"status\":%d,\"D\":%d,\"clone_index\":%d,",stage,playback_frame,z->start,t,arm,dt_status(),D,ci);
  sh_vec("measurement",val,3);sh_vec("gt",z->gt,3);sh_vec("prediction",prediction,3);sh_vec("R_anchor",savedcl[ci].R,9);sh_vec("anchor_before",savedcl[ci].p,3);sh_vec("anchor_after",clones[ci].p,3);sh_vec("pos_before",savedp,3);sh_vec("pos_after",pos,3);sh_vec("vel_before",savedv,3);sh_vec("vel_after",vel,3);sh_vec("R0_before",savedR0,9);sh_vec("R0_after",R0,9);sh_vec("R_before",savedR,9);sh_vec("R_after",R,9);sh_vec("bg_before",savedbg,3);sh_vec("bg_after",bg,3);sh_vec("ba_before",savedba,3);sh_vec("ba_after",ba,3);sh_vec("R_anchor_after",clones[ci].R,9);if(arm==0) {sh_mat("P_before",savedP,D,MAXD);sh_mat("P_after",Pm,D,MAXD);}fprintf(stderr,"\"end\":0}\n");
 }
 memcpy(Pm,savedP,sizeof Pm);memcpy(R,savedR,sizeof R);memcpy(R0,savedR0,sizeof R0);memcpy(vk_nom,savedvk,sizeof vk_nom);memcpy(vel,savedv,sizeof vel);memcpy(pos,savedp,sizeof pos);memcpy(bg,savedbg,sizeof bg);memcpy(ba,savedba,sizeof ba);memcpy(clones,savedcl,sizeof clones);memset(&dt_factor,0,sizeof dt_factor);upd_reuse=0;
}
