// Non-periodic textured pair with a known shift; writes NHWC and NCHW u8 variants.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint32_t h2(int x,int y){uint32_t h=x*374761393u+y*668265263u;h=(h^(h>>13))*1274126177u;return h^(h>>16);}
static float vn(float x,float y){int xi=floorf(x),yi=floorf(y);float fx=x-xi,fy=y-yi;fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);
#define V(a,b) ((h2(a,b)&0xffff)/65535.f)
float a=V(xi,yi)*(1-fx)+V(xi+1,yi)*fx,b=V(xi,yi+1)*(1-fx)+V(xi+1,yi+1)*fx;return a*(1-fy)+b*fy;}
static float tex(float x,float y,int c){return 0.5f*vn(x/23+c*7,y/23)+0.3f*vn(x/7,y/7+c*3)+0.2f*vn(x/2.5f,y/2.5f);}
int main(int ac,char**av){int W=atoi(av[1]),H=atoi(av[2]);float dx=atof(av[3]),dy=atof(av[4]);
 uint8_t*nhwc=malloc(W*H*6),*nchw=malloc(W*H*6);
 for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int f=0;f<2;f++)for(int c=0;c<3;c++){
  float v=f?tex(x-dx,y-dy,c):tex(x,y,c);int q=(int)(v*255+.5f);q=q<0?0:q>255?255:q;
  nhwc[((size_t)y*W+x)*6+f*3+c]=q; nchw[(size_t)(f*3+c)*W*H+(size_t)y*W+x]=q;}
 char fn[128];sprintf(fn,"n_%s_%s_nhwc.raw",av[3],av[4]);FILE*o=fopen(fn,"wb");fwrite(nhwc,1,W*H*6,o);fclose(o);
 sprintf(fn,"n_%s_%s_nchw.raw",av[3],av[4]);o=fopen(fn,"wb");fwrite(nchw,1,W*H*6,o);fclose(o);return 0;}
