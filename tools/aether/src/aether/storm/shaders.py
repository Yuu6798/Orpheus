"""Embedded GLSL 3.30 shader sources for Stage V2 3-layer hybrid storm rendering.

Keeping all GLSL shaders as pure Python string constants ensures wheel/sdist isolation
(`.github/check-aether.py` and `.github/check-ecosystem-pins.py`) without non-Python data files.
Includes uniform-control-flow `dFdx/dFdy` + `textureGrad` hardware determinism, Voronoi-mip Thin-Lens
`textureLod` DoF, 2.5D normal-mapped sky bounce, sub-water piezo rings, and parameterized character palettes.
"""

from __future__ import annotations

import re

from .lights import HIKARI_GLSL

BUTAI_GLSL = """
uint bt_mix(uvec3 q){ uint h=(q.x*0x8da6b343u)^(q.y*0xd8163841u)^(q.z*0xcb1ab31fu); h^=h>>15; h*=0x2c1b3c6du; h^=h>>12; h*=0x297a2d39u; h^=h>>15; return h; }
float bt_rnd(ivec3 i){ return float(bt_mix(uvec3(i))>>8)*1.1920929e-7-1.; }
vec4 bt_noise(vec3 x){
  vec3 c=floor(x), f=x-c; ivec3 i=ivec3(c); vec3 u=f*f*f*(f*(f*6.-15.)+10.), d=30.*f*f*(f*(f-2.)+1.);
  float a=bt_rnd(i), b=bt_rnd(i+ivec3(1,0,0)), e=bt_rnd(i+ivec3(0,1,0)), g=bt_rnd(i+ivec3(1,1,0)), h=bt_rnd(i+ivec3(0,0,1)), k=bt_rnd(i+ivec3(1,0,1)), l=bt_rnd(i+ivec3(0,1,1)), m=bt_rnd(i+ivec3(1,1,1));
  float k1=b-a, k2=e-a, k3=h-a, k4=a-b-e+g, k5=a-e-h+l, k6=a-b-h+k, k7=-a+b+e-g+h-k-l+m;
  return vec4(a+k1*u.x+k2*u.y+k3*u.z+k4*u.x*u.y+k5*u.y*u.z+k6*u.z*u.x+k7*u.x*u.y*u.z, d*vec3(k1+k4*u.y+k6*u.z+k7*u.y*u.z, k2+k5*u.z+k4*u.x+k7*u.z*u.x, k3+k6*u.x+k5*u.y+k7*u.x*u.y)); }
const mat3 BT_R=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
float bt_keep(float f,float px){ return 1.-smoothstep(.28,.85,f*px); }
vec4 bt_fbm(vec3 p,float f,int n,float px,float gain){
  vec4 s=vec4(0.); float a=1.,t=0.; mat3 R=mat3(1.);
  for(int i=0;i<n;i++){ float k=a*bt_keep(f,px); if(k>.002){ vec4 q=bt_noise(R*p*f+float(i)*17.31); s+=k*vec4(q.x,f*(q.yzw*R)); } t+=a; a*=gain; f*=2.07; R=BT_R*R; }
  return s/t; }
vec4 bt_streak(vec3 p,vec3 f,float px){ float k=bt_keep(max(f.x,max(f.y,f.z)),px); if(k<.002) return vec4(0.); vec4 q=bt_noise(p*f); return k*vec4(q.x,f*q.yzw); }
float bt_slope(float a,float b,float x){ float t=clamp((x-a)/(b-a),0.,1.); return 6.*t*(1.-t)/(b-a); }

void surface(in int mat,in vec3 P,in vec3 Ng,in vec3 col,in vec4 U,in float wet,out vec3 albedo,out vec3 N,out float rough,out float metal,out vec3 emit){
  N=normalize(Ng); metal=0.; emit=vec3(0.); albedo=col; rough=.8; vec3 G=vec3(0.);
  float px=clamp(sqrt(length(dFdx(P))*length(dFdy(P)))*1.15,1e-4,8.); vec3 q=P+U.y*vec3(41.3,17.9,29.7); float h01=.5, line=0., film=0.; wet=clamp(wet,0.,1.);
  if(mat==0||mat==7){
    bool soil=mat==7; vec4 big=bt_fbm(q,.9,3,px,.6), mid=bt_fbm(q+7.3,7.,5,px,.66), fin=bt_fbm(q+3.1,120.,3,px,.75), cl=bt_fbm(q+15.,3.4,3,px,.55);
    float cs=sign(cl.x), cleft=1.-abs(cl.x)*2.2;
    float ed=soil?.25:U.w, jo=1.-smoothstep(.0,.085,ed+.05*mid.x+.03*cl.x);
    float stain=smoothstep(-.10,.42,bt_fbm(q+41.,2.3,4,px,.62).x);
    albedo=col*(1.+.30*big.x+.30*mid.x+.22*fin.x+.10*cleft)*mix(vec3(1.),vec3(.66,.66,.72),stain*.75);
    G+=mid.yzw*(soil?.020:.0125)-cs*cl.yzw*(soil?.02:.011)+fin.yzw*.00085;
    float edge=smoothstep(.42,1.,U.x+.55*mid.x); albedo*=1.+.26*edge;
    float dirt=max(smoothstep(.72,.20,U.z+.22*big.x+.12*mid.x),jo*.75*step(.35,N.z)*(1.-.5*edge)); albedo*=mix(vec3(1.),vec3(.44,.42,.38),dirt*.85);
    float ms=smoothstep(.12,.36,.60*big.x+.45*mid.x+.28*cl.x+.55*(1.-U.z)+.30*jo+(soil?.0:-.24))*smoothstep(-.25,.45,N.z)*(1.-.75*edge)*smoothstep(-.05,.05,P.z);
    albedo=mix(albedo,vec3(.026,.046,.012)*(1.+.9*fin.x+.6*mid.x),ms*.90); G+=fin.yzw*ms*.0034+mid.yzw*ms*.006;
    rough=mix(.72,.95,ms)+.10*mid.x-.10*edge; h01=clamp(.48+.55*mid.x+.30*cl.x+.28*big.x-.25*edge-.14*jo,0.,1.); line=1.-smoothstep(.004,.034,P.z-.014*mid.x-.008*big.x);
  } else if(mat==1||mat==2){
    vec3 f=U.w<.25?vec3(1.,1.,.05):(U.w<.75?vec3(.05,1.,1.):vec3(1.,.05,1.)); vec4 g1=bt_streak(q,f*42.,px), big=bt_fbm(q+2.,1.1,3,px,.6), ch=bt_fbm(q+31.,6.5,4,px,.62);
    vec3 bare=mix(vec3(.150,.108,.078),vec3(.085,.070,.060),.5+.5*big.x)*(1.+.55*g1.x); G+=g1.yzw*.0011;
    if(mat==1){ float a=ch.x+.30*g1.x+.34*(U.x-.35)+.30*(1.-U.z)+.16*big.x-.10, pe=smoothstep(.20,.27,a); albedo=mix(col*(1.+.30*big.x),bare,pe); rough=mix(.40+.12*ch.x,.82,pe); }
    else { albedo=col*(bare/vec3(.118,.089,.069)); rough=.78; }
    albedo*=mix(.55,1.,smoothstep(.05,.55,U.z)); h01=clamp(.45+.5*ch.x,0.,1.);
  } else if(mat==3){
    vec4 big=bt_fbm(q,1.7,3,px,.6), mid=bt_fbm(q+4.,16.,3,px,.6); albedo=col*(1.+.55*big.x+.35*mid.x); G+=mid.yzw*.0016; rough=.40+.18*mid.x; h01=clamp(.45+.5*mid.x,0.,1.);
  } else if(mat==4){
    float fb=bt_fbm(q*vec3(1.,1.,.35),60.,3,px,.7).x, g=clamp(U.w,0.,2.); albedo=vec3(.50,.45,.37); rough=.85; emit=mix(col*vec3(1.,.66,.40),col*vec3(1.,1.06,1.20),smoothstep(.35,1.,g))*g*g*3.1*(1.+.16*fb);
  } else if(mat==5){
    vec4 a=bt_fbm(q,55.,3,px,.75); albedo=col*(1.+.55*a.x)*mix(.45,1.,U.x*.7+.3); G+=a.yzw*.0016; rough=.88; h01=clamp(.5+.5*a.x,0.,1.);
  } else if(mat==6){
    vec4 a=bt_fbm(q,U.w>.5?4.:7.,3,px,.65); albedo=col*(1.+.55*a.x); G+=a.yzw*(U.w>.5?.004:.020); rough=U.w>.5?.9:.78; h01=.4;
  } else if(mat==8){
    float ve=1.-smoothstep(.02,.12+px*6.,U.w), a=bt_fbm(q,40.,3,px,.6).x; albedo=col*(1.+.28*a)+vec3(.16,.07,.02)*ve*.55*clamp(.004/px,0.,1.); rough=.46; h01=.3;
  } else if(mat==9){
    float a=bt_fbm(q,24.,3,px,.6).x; albedo=col*(1.+.07*a); rough=.72; h01=.5;
  } else {
    vec4 a=bt_fbm(q,18.,4,px,.62); float pa=smoothstep(.02,.5,a.x+.8*(1.-U.z)-.18); metal=.72-.6*pa; albedo=mix(col*(1.+.2*a.x),vec3(.075,.085,.065),pa*.75); G+=a.yzw*.0012; rough=mix(.30,.68,pa); h01=clamp(.5+.5*a.x,0.,1.);
  }
  if(mat!=4){
    film=max(smoothstep(h01*.62,h01*.62+.34,wet),line*.92); float soft=mat==5||mat==6||mat==9?1.:0., sat_l=dot(albedo,vec3(.3,.5,.2)), soak=mat==1||mat==3||mat==10?.72:(mat==8||mat==9?.80:.40);
    albedo=mix(albedo,max(mix(vec3(sat_l),albedo,1.28),0.)*soak,film); float pud=film*smoothstep(.56,.34,h01)*smoothstep(.90,.985,Ng.z)*smoothstep(.45,.85,wet); rough=mix(mix(rough,mix(.17+.12*h01,.50,soft),film),.045,pud*(1.-soft)); G*=mix(mix(1.,.42,film),.04,pud);
  }
  G-=dot(G,N)*N; N=normalize(N-G); rough=clamp(rough,.04,1.);
}
"""

COMMON_GLSL = """
uniform vec3 eye; uniform float time;
uniform vec3 uMoonDir, uMoonCol, uSkyUp, uSkySide, uBounce;
uniform int uLampN; uniform vec4 uLamp[16]; uniform vec3 uLampC[16];
uniform sampler2D uShMoon, uShBolt, uSkyMap;
uniform mat4 uShMoonM, uShBoltM[2]; uniform ivec4 uShRange; uniform vec3 uShPos[2];
uniform mat4 uSkyM[36]; uniform vec3 uSkyD[36]; uniform int uSkyN; uniform vec4 uSkyC;
uniform vec3 uFog; uniform vec4 uFogK;
float sat(float x){return clamp(x,0.,1.);}
float hz1(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
vec2 hz2(vec2 p){return fract(sin(vec2(dot(p,vec2(127.1,311.7)),dot(p,vec2(269.5,183.3))))*43758.5453);}
float nz2(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hz1(i),hz1(i+vec2(1,0)),f.x),mix(hz1(i+vec2(0,1)),hz1(i+vec2(1,1)),f.x),f.y);}
float fbz2(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*nz2(p);p=mat2(1.6,1.2,-1.2,1.6)*p;a*=.5;}return s;}
float shadowMap(sampler2D m,vec3 q,float px,float bias,vec2 lo,vec2 hi){
    if(any(lessThan(q.xy,vec2(0.)))||any(greaterThan(q.xy,vec2(1.)))||q.z>1.)return 1.;
    float s=0.;vec2 t=px/vec2(textureSize(m,0));
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 u=mix(lo,hi,q.xy)+vec2(x,y)*t;s+=step(q.z-bias,texture(m,clamp(u,lo+t*.5,hi-t*.5)).r);}
    return s/9.;
}
float moonShadow(vec3 P,vec3 N){ vec4 q=uShMoonM*vec4(P+N*.006,1.); return shadowMap(uShMoon,q.xyz*.5+.5,1.6,.0006,vec2(0.),vec2(1.)); }
float boltShadow(int k,vec3 P,vec3 N){
    vec4 q=uShBoltM[k]*vec4(P+N*.012,1.); if(q.w<=0.)return 1.; vec3 a=q.xyz/q.w*.5+.5; return shadowMap(uShBolt,a,1.8,.00035,vec2(0.,.5*float(k)),vec2(1.,.5*float(k)+.5)); }
float figureOpen(vec3 P,vec3 N){
    if(uSkyC.w<=0.)return 1.; float a=0.,b=0.;
    for(int i=0;i<uSkyN;i++){ vec3 d=uSkyD[i]; float w=dot(N,d); if(w<=.02)continue; w*=.35+.65*max(0.,.5+.5*d.z); b+=w;
        vec3 q=(uSkyM[i]*vec4(P+N*.006+d*.004,1.)).xyz*.5+.5; if(any(lessThan(q.xy,vec2(.002)))||any(greaterThan(q.xy,vec2(.998)))){a+=w;continue;}
        vec2 o=vec2(float(i%6),float(i/6)),u=(o+q.xy)/6.; a+=w*smoothstep(-.0035,.0005,texture(uSkyMap,u).r-q.z); }
    return b>0.?a/b:1.;
}
float keyOpen(vec3 P,vec3 N){
    if(uSkyC.w<=0.)return 1.; float a=0.; for(int i=24;i<36;i++){ vec3 d=uSkyD[i]; vec3 q=(uSkyM[i]*vec4(P+N*.006+d*.004,1.)).xyz*.5+.5; if(any(lessThan(q.xy,vec2(.002)))||any(greaterThan(q.xy,vec2(.998)))){a+=1.;continue;} vec2 u=(vec2(float(i%6),float(i/6))+q.xy)/6.; a+=smoothstep(-.0035,.0005,texture(uSkyMap,u).r-q.z); } return a/12.; }
vec3 lampLight(vec3 P,vec3 N,float wrap){ vec3 s=vec3(0.); for(int i=0;i<uLampN;i++){vec3 d=uLamp[i].xyz-P;float r2=dot(d,d),r=sqrt(r2),R=uLamp[i].w;float f=pow(sat(1.-pow(r/R,4.)),2.)/(r2+.06);s+=uLampC[i]*f*sat((dot(N,d)/r+wrap)/(1.+wrap));} return s; }
vec3 lampSpec(vec3 P,vec3 N,vec3 V,float rough){ vec3 s=vec3(0.); float a=rough*rough,a2=a*a; for(int i=0;i<uLampN;i++){vec3 d=uLamp[i].xyz-P;float r2=dot(d,d),r=sqrt(r2),R=uLamp[i].w;vec3 L=d/r,H=normalize(L+V);float nl=sat(dot(N,L));if(nl<=0.)continue;float nh=sat(dot(N,H)),q=nh*nh*(a2-1.)+1.;float f=pow(sat(1.-pow(r/R,4.)),2.)/(r2+.06);s+=uLampC[i]*f*nl*min(a2/(3.14159*q*q),60.)*.25;} return s; }
vec3 ambient(vec3 N){ float u=N.z*.5+.5; return mix(uBounce,mix(uSkySide,uSkyUp,smoothstep(.35,1.,u)),smoothstep(0.,.55,u)); }
float ggx(vec3 N,vec3 V,vec3 L,float rough){ vec3 H=normalize(L+V); float a=rough*rough,a2=a*a,nh=sat(dot(N,H)),q=nh*nh*(a2-1.)+1.; return min(a2/(3.14159*q*q),80.)*sat(dot(N,L))*.25; }
vec4 fogAt(vec3 P){ vec3 d=P-eye; float r=length(d); float k=uFogK.x*r+uFogK.z*(1.-exp(-max(0.,r-3.)*.10))*exp(-max(P.z,0.)*uFogK.y); return vec4(uFog,1.-exp(-k)); }
"""

WAVE_GLSL = """
uniform int uWaveN; uniform vec4 uWave[10]; uniform vec4 uWaveK[10];
float ringwave(float r,float t,float R){
    float h=0.; for(int k=0;k<4;k++){ float lam=.52*pow(.56,float(k)),c=sqrt(9.8*lam/6.2832+.00045*6.2832/lam),cg=c*.62,x=r-R*.8-cg*t*1.35; float env=exp(-pow(x/(.16+.34*lam+.16*t),2.)); h+=env*sin(6.2832*(x/lam+.25-(c-cg)*t/lam*.5))*lam*.095*exp(-t*(.52+.48*float(k)))/sqrt(1.+r*2.0); }
    return h*smoothstep(0.,.05,t);
}
float crownz(vec2 q,float t,float R,float hgt){
    if(hgt<=0.||t<=0.||t>.72)return 0.;
    float r=length(q),a=atan(q.y,q.x);
    float r0=R*(.76+1.60*(1.-exp(-t*4.6))),w=.038+.11*t;
    float up=sin(3.14159*pow(sat(t/.68),.56))*(1.-smoothstep(.48,.72,t));
    float e=exp(-pow((r-r0)/w,2.));
    float spikes=.52+.24*sin(a*13.+2.*sin(a*3.))+.16*sin(a*29.+1.+t*9.)+.12*sin(a*53.-t*14.);
    return hgt*up*e*spikes;
}
float waveh(vec2 p){ float h=0.; for(int i=0;i<uWaveN;i++){ vec2 q=p-uWave[i].xy; float t=uWave[i].z; if(t<=0.||t>6.)continue; h+=uWave[i].w*ringwave(length(q),t,uWaveK[i].x)+crownz(q,t,uWaveK[i].x,uWaveK[i].y); } return h; }
vec3 wave(vec2 p){ return vec3(0.,0.,dot(p,p)<90.?waveh(p):0.); }
"""

REST_GLSL = """
vec3 restDiffuse(vec3 P,vec3 n,float w){ ivec4 r=uShRange; vec3 s=vec3(0.); if(r.x>0)s+=boltDiffuseRange(P,n,w,0,r.x); if(r.z>r.y)s+=boltDiffuseRange(P,n,w,r.y,r.z); int e=max(r.y,r.w); if(uSegN>e)s+=boltDiffuseRange(P,n,w,e,uSegN); return s; }
vec3 restSpec(vec3 P,vec3 n,vec3 v,float ro){ ivec4 r=uShRange; vec3 s=vec3(0.); if(r.x>0)s+=boltSpecRange(P,n,v,ro,0,r.x); if(r.z>r.y)s+=boltSpecRange(P,n,v,ro,r.y,r.z); int e=max(r.y,r.w); if(uSegN>e)s+=boltSpecRange(P,n,v,ro,e,uSegN); return s; }
"""

SHADER_INCLUDES: dict[str, str] = {
    "common": COMMON_GLSL,
    "wave": WAVE_GLSL,
    "bolt": HIKARI_GLSL,
    "surface": BUTAI_GLSL,
    "rest": REST_GLSL,
}

SHADER_SOURCES: dict[str, str] = {
    "post.vert": "#version 330\nout vec2 uv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.-1.,0.,1.); }\n",
    "add.frag": "#version 330\nin vec2 uv; out vec4 o; uniform sampler2D a; uniform float k,cap;\nvoid main(){ vec4 q=texture(a,uv); vec3 c=q.rgb; if(any(isnan(c))||any(isinf(c)))c=vec3(0.); o=vec4(min(c,vec3(cap))*k,q.a*k); }\n",
    "down.frag": "#version 330\nin vec2 uv; out vec4 o; uniform sampler2D a; uniform float cap;\nvoid main(){ vec2 p=1./vec2(textureSize(a,0)); vec3 s=vec3(0.); float w=0.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec3 c=min(texture(a,uv+vec2(x,y)*p*1.25).rgb,vec3(cap)); float k=(x==0?2.:1.)*(y==0?2.:1.); s+=c*k; w+=k; } o=vec4(s/w,1.); }\n",
    "up.frag": "#version 330\nin vec2 uv; out vec4 o; uniform sampler2D a,b; uniform float k;\nvoid main(){ vec2 p=1./vec2(textureSize(a,0)); vec3 s=vec3(0.); float w=0.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ float q=(x==0?2.:1.)*(y==0?2.:1.); s+=texture(a,uv+vec2(x,y)*p).rgb*q; w+=q; } o=vec4(texture(b,uv).rgb+s/w*k,1.); }\n",
    "depth.vert": "#version 330\nuniform mat4 VP; uniform float dt; layout(location=0) in vec3 P0; layout(location=2) in vec3 P1;\nvoid main(){gl_Position=VP*vec4(mix(P0,P1,dt),1.);}\n",
    "depth.frag": "#version 330\nvoid main(){}\n",
    "faceao.vert": "#version 330\n#include <common>\nlayout(location=0) in vec3 P0; layout(location=1) in vec3 N0; out vec2 oS;\nvoid main(){ vec3 m=normalize(N0+vec3(0.,0.,1e-6)); oS=vec2(figureOpen(P0,m),keyOpen(P0,m)); gl_Position=vec4(0.); }\n",
    "sky.vert": "#version 330\nuniform mat3 uCam; uniform vec2 uFov; out vec3 D; out vec2 uv;\nvoid main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.; uv=p*.5+.5; D=uCam*vec3(p*uFov,1.); gl_Position=vec4(p,.9999999,1.); }\n",
    "sky.frag": """in vec3 D; in vec2 uv; out vec4 o;
uniform int uMirror, uGlowN, uHasSkyTex;
uniform vec3 uZen, uHor, uCloud;
uniform vec4 uGlow[8]; uniform vec3 uGlowC[8];
uniform float uFlash, uCloudH, uSkyGain, uCharge;
uniform sampler2D uSkyDome, uSkyNorm;
float cl(vec2 p){ vec2 w=vec2(fbz2(p*.55+time*.012),fbz2(p*.55+7.3-time*.010)); return fbz2(p+1.9*w+vec2(time*.02,0.)); }
void main(){
    vec3 d=normalize(D); if(uMirror==1)d.z=-d.z; float z=d.z;
    if(uHasSkyTex==1){
        float yaw=atan(d.x,d.y), elev=asin(clamp(z,-1.,1.));
        float v_base=clamp(.935-elev/.84,.012,.988);
        float u_far=fract(.435+yaw/2.55+.0007*eye.x+time*.0018);
        float u_mid=fract(.435+yaw/2.55+.0035*eye.x+time*.0044);
        vec3 far_rgb=pow(max(texture(uSkyDome,vec2(u_far,clamp(v_base*.92,.012,.985))).rgb,vec3(0.)),vec3(2.2));
        vec3 mid_rgb=pow(max(texture(uSkyDome,vec2(u_mid,v_base)).rgb,vec3(0.)),vec3(2.2));
        vec4 nd=texture(uSkyNorm,vec2(u_mid,v_base));
        vec3 Nc=normalize(nd.xyz*2.-1.); float dens=nd.a;
        vec3 dome=mix(far_rgb*vec3(.54,.62,.90),mid_rgb*vec3(.66,.74,.96),dens);
        float luma=dot(dome,vec3(.2126,.7152,.0722));
        dome*=(.72+.78*smoothstep(.008,.15,luma))*uSkyGain;
        vec3 Lmoon=normalize(vec3(uMoonDir.x,uMoonDir.z,.52));
        dome+=uMoonCol*.22*sat(dot(Nc,Lmoon))*dens*uSkyGain;
        float tc=uCloudH/max(z+.08,.03); vec2 qc=(eye.xy+d.xy*tc)/uCloudH;
        float crev=dens*sat(1.08-luma*3.2);
        vec3 boltLit=vec3(0.);
        for(int i=0;i<uGlowN;i++){
            vec2 e=qc-uGlow[i].xy/uCloudH; float r2=dot(e,e);
            float att=uGlow[i].w/(.045+r2*2.2)*.044;
            vec3 Lbolt=normalize(vec3(-e.x*1.75,-e.y*1.35,.52));
            float nb=sat(dot(Nc,Lbolt))*dens;
            boltLit+=uGlowC[i]*att*(.32+1.40*nb+.95*crev);
        }
        float centerVault=exp(-2.8*abs(yaw))*exp(-2.0*abs(elev-.28));
        boltLit+=vec3(.36,.25,.92)*crev*centerVault*(.12*uCharge+.38*uFlash);
        boltLit+=vec3(.50,.40,1.)*uFlash*(.07+.22*dens)*(.45+.55*centerVault)*.42;
        float up=smoothstep(-.04,.09,z), zenFade=smoothstep(.66,.97,z);
        vec3 zenCol=max(uZen*3.2,vec3(.006,.009,.030)*uSkyGain);
        vec3 c=mix(uHor*1.5+vec3(.010,.014,.038)*uSkyGain,mix(dome,zenCol,zenFade),up)+boltLit*up;
        float hMist=exp(-13.*abs(elev-.012));
        c+=vec3(.012,.016,.042)*hMist*(.75+.45*uCharge)*uSkyGain;
        o=vec4(mix(c,uFog,exp(-max(z,0.)*14.)*.50),0.);
        return;
    }
    vec3 c=mix(uHor,uZen,smoothstep(-.02,.55,z));
    float t=uCloudH/max(z+.06,.02); vec2 q=(eye.xy+d.xy*t)/uCloudH; float far=exp(-max(0.,length(q)-1.2)*.22);
    float a=cl(q*1.35), b=cl(q*1.35+vec2(.09,.05)); float den=smoothstep(.34,.78,a), edge=sat((a-b)*5.+.5);
    vec3 lit=uCloud*(.35+.9*edge)*den; float up=smoothstep(-.03,.10,z);
    for(int i=0;i<uGlowN;i++){ vec2 e=q-uGlow[i].xy/uCloudH; float r2=dot(e,e); float k=uGlow[i].w/(.03+r2*3.2)*.030; lit+=uGlowC[i]*k*(.25+1.25*edge)*(.30+.90*den); }
    lit+=vec3(.50,.40,1.)*uFlash*(.10+.28*edge)*den*.55;
    c+=lit*up*mix(.25,1.,far); o=vec4(mix(c,uFog,exp(-max(z,0.)*16.)*.55),0.);
}
""",
    "stage.vert": """#version 330
uniform mat4 VP; uniform float time, uWind;
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN; layout(location=2) in vec3 aC; layout(location=3) in float aM; layout(location=4) in vec4 aU;
out vec3 P,N,C; out vec4 U; flat out int mat;
void main(){
    int m=int(aM+.5); vec3 p=aP;
    if(m==11){
        float sw=aU.w*uWind, gust=.65+.35*sin(time*.85-p.x*.18-p.y*.12);
        float w1=sin(p.x*.75+p.y*.45-time*2.15), w2=cos(p.x*1.60-p.z*.90-time*3.60);
        p.x+=sw*gust*(.055*w1+.022*w2); p.z+=sw*gust*.016*w2;
    } else if(m==6&&aU.w<.5){
        float tip=aU.x*uWind, amp=p.z<.6?.026:.045;
        p.x+=tip*amp*(sin(time*2.4+p.x*1.3+p.y*.9)+.4*sin(time*4.7+aU.y*19.));
        p.y+=tip*amp*.6*cos(time*2.1+p.y*1.1+aU.y*13.);
    } else if(m==9&&aC.b>.7){
        float hang=clamp(3.85-p.z,0.,.55)*uWind;
        p.x+=hang*.055*sin(time*4.6+p.x*3.7+aU.y*9.);
        p.y-=hang*.035*(.5+.5*cos(time*5.8+p.x*2.9));
    } else if(m==8&&p.z>.35){
        float tip=(.35+.65*aU.x)*uWind;
        p.x+=tip*.032*sin(time*3.2+p.x*2.1+aU.y*17.);
        p.z+=tip*.018*cos(time*3.9+p.y*2.3+aU.y*11.);
    }
    P=p; N=aN; C=aC; U=aU; mat=m; gl_Position=VP*vec4(p,1.);
}
""",
    "stage.frag": """in vec3 P,N,C; in vec4 U; flat in int mat;
uniform int uMirror, uHasCanopyTex, uHasStoneTex;
uniform sampler2D uMirrorTex, uCanopyTex, uStoneTex;
uniform vec2 uPix; uniform float uWetZ, uBoltGain, uCharge;
layout(location=0) out vec4 o;
void main(){
    // Uniform-control-flow analytical derivatives for hardware-GPU 1-bit determinism (GLSL 3.30 Sec 8.7)
    vec2 st_uv=P.xy*.24, st_dx=dFdx(st_uv), st_dy=dFdy(st_uv);
    vec2 ca_uv=clamp(U.xy,vec2(.005),vec2(.995)), ca_dx=dFdx(ca_uv), ca_dy=dFdy(ca_uv);
    if(uMirror==1&&P.z<.0)discard;
    vec3 V=normalize(eye-P),g=normalize(N);
    if(mat==8||mat==9||mat==6||mat==11){if(dot(g,V)<0.)g=-g;}
    if(mat==11){
        if(uHasCanopyTex==0)discard;
        vec4 tex=textureGrad(uCanopyTex,ca_uv,ca_dx,ca_dy);
        float edgeFade=smoothstep(.01,.16+.10*nz2(ca_uv*19.),min(ca_uv.x,1.-ca_uv.x))
                      *smoothstep(.01,.13+.08*nz2(ca_uv*23.+3.1),ca_uv.y);
        float leafBreak=.26+.20*nz2(ca_uv*68.);
        if(tex.a*edgeFade<leafBreak)discard;
        vec3 alb=pow(max(tex.rgb,vec3(0.)),vec3(2.2))*.56;
        float rim=pow(1.-sat(dot(g,V)),2.2);
        vec3 c=alb*(ambient(g)*1.35+uMoonCol*(.28+.72*sat(dot(g,uMoonDir)))+lampLight(P,g,.55)*1.25);
        vec3 bd=boltDiffuse(P,g,.42)*uBoltGain;
        c+=alb*bd*1.15+bd*rim*vec3(.30,.24,.62)*.22+alb*vec3(.24,.20,.65)*rim*(.08+.18*uCharge);
        vec4 f=fogAt(P); o=vec4(mix(c,f.rgb,f.a),0.);
        return;
    }
    float wet=(mat==0||mat==7||mat==8)?sat(.55+.45*smoothstep(uWetZ,0.,P.z)):.25*smoothstep(3.,0.,P.z);
    vec3 alb,n,em; float ro,me; surface(mat,P,g,C,U,wet,alb,n,ro,me,em);
    if((mat==0||mat==7)&&uHasStoneTex==1){
        vec3 st=pow(max(textureGrad(uStoneTex,st_uv,st_dx,st_dy).rgb,vec3(0.)),vec3(2.2));
        alb*=mix(vec3(1.),clamp(st/max(dot(st,vec3(.3333)),.025),vec3(.55),vec3(1.55)),.34);
    }
    float ao=U.z, open=uMirror==1?1.:figureOpen(P,g); float oc=ao*mix(.18,1.,open);
    float ms=uMirror==1?1.:moonShadow(P,g); vec3 c=alb*(ambient(n)*oc+uMoonCol*sat(dot(n,uMoonDir))*ms);
    c+=alb*lampLight(P,n,.15)*mix(.45,1.,ao);
    float s0=1.,s1=1.;
    if(uMirror==0){s0=uShRange.y>uShRange.x?boltShadow(0,P,g):1.;s1=uShRange.w>uShRange.z?boltShadow(1,P,g):1.;}
    vec3 bd=boltDiffuseRange(P,n,.06,uShRange.x,uShRange.y)*s0+boltDiffuseRange(P,n,.06,uShRange.z,uShRange.w)*s1+restDiffuse(P,n,.06);
    c+=alb*bd*uBoltGain*mix(.5,1.,oc);
    if(uMirror==0){
        float F=mix(.04,1.,pow(1.-sat(dot(n,V)),5.)); F=mix(F,1.,me);
        vec3 bs=boltSpecRange(P,n,V,ro,uShRange.x,uShRange.y)*s0+boltSpecRange(P,n,V,ro,uShRange.z,uShRange.w)*s1+restSpec(P,n,V,ro);
        vec3 sp=bs*uBoltGain+lampSpec(P,n,V,ro)+uMoonCol*ggx(n,V,uMoonDir,ro)*ms; sp*=mix(vec3(F),alb*3.,me)*mix(.35,1.,oc); c+=sp/(1.+(.30+1.6*me)*max(max(sp.r,sp.g),sp.b));
        float gl=(1.-ro)*wet*smoothstep(.75,.97,g.z)*smoothstep(.45,.0,P.z); if(gl>.02){ vec2 uv=gl_FragCoord.xy*uPix+(n.xy-g.xy)*vec2(.10,.22); c+=textureLod(uMirrorTex,clamp(uv,.002,.998),1.+ro*5.2).rgb*gl*F*2.4*mix(.4,1.,oc); }
    }
    c+=em; vec4 f=fogAt(P); c=mix(c,f.rgb,f.a); o=vec4(c,0.);
}
""",
    "water.vert": "#version 330\n#include <common>\n#include <wave>\nuniform mat4 VP; layout(location=0) in vec2 aR; out vec3 P; out float H0;\nvoid main(){ vec2 p=aR; vec3 w=wave(p); P=vec3(p,w.z); H0=w.z; gl_Position=VP*vec4(P,1.); }\n",
    "water.frag": """#version 330
#include <common>
#include <bolt>
#include <rest>
#include <wave>
in vec3 P; in float H0; out vec4 o;
uniform sampler2D uMirrorTex,uSceneTex,uSceneDep; uniform vec2 uPix; uniform vec3 uDeep,uScat; uniform float uWind,uBoltGain,uNear,uFar,uCharge;
float rip(vec2 p,float fw){ float a=0.; vec2 q=p; float amp=1.,f=1.; for(int i=0;i<4;i++){ float an=.7+1.9*float(i); vec2 d=vec2(cos(an),sin(an)); float k=5.5*f; a+=amp*(sin(dot(q,d)*k+time*(1.1+.9*float(i))+3.*nz2(q*.8*f+float(i)*3.1))*.5+nz2(q*k*.55+time*.35*d)-.5)*exp(-pow(fw*k*.35,2.)); amp*=.55; f*=1.85; } return a; }
void main(){
    vec3 V=eye-P; float dist=length(V); V/=dist; vec2 p=P.xy; float fw=max(length(dFdx(p)),length(dFdy(p))); float e=max(.006,fw*.75);
    float w0=waveh(p); vec2 g=(vec2(waveh(p+vec2(e,0.)),waveh(p+vec2(0.,e)))-w0)/e; float h0=rip(p,fw); vec2 gr=(vec2(rip(p+vec2(e,0.),fw),rip(p+vec2(0.,e),fw))-h0)/e*uWind*.0042; g=clamp(g,-3.,3.)+gr; vec3 n=normalize(vec3(-g,1.));
    vec2 uv=gl_FragCoord.xy*uPix; float fade=1./(1.+dist*.10); vec2 off=vec2(dot(n.xy,normalize(vec2(-V.y,V.x)+1e-6)),dot(n.xy,-normalize(V.xy+1e-6)))*vec2(.16,.30)*fade;
    float F=.025+.975*pow(1.-sat(dot(n,V)),4.8); F=mix(F,1.,.065);
    vec3 refl=textureLod(uMirrorTex,clamp(uv+off,.002,.998),.30+2.1*sat(length(g)*1.35)).rgb; refl/=1.+.10*max(max(refl.r,refl.g),refl.b);
    vec2 uv2=clamp(uv-off*.35,.002,.998); float zs=texture(uSceneDep,uv2).r; float zn=2.*uNear*uFar/(uFar+uNear-(2.*zs-1.)*(uFar-uNear)), zw=2.*uNear*uFar/(uFar+uNear-(2.*gl_FragCoord.z-1.)*(uFar-uNear)); float th=(zn-zw)*dist/max(zw,1e-3);
    if(th<0.){uv2=uv;zs=texture(uSceneDep,uv).r;zn=2.*uNear*uFar/(uFar+uNear-(2.*zs-1.)*(uFar-uNear));th=max(0.,(zn-zw)*dist/max(zw,1e-3));}
    vec3 bed=textureLod(uSceneTex,uv2,0.).rgb; vec3 att=exp(-th*uDeep); float open=figureOpen(vec3(p,.01),vec3(0.,0.,1.));
    float s0=uShRange.y>uShRange.x?boltShadow(0,vec3(p,.01),vec3(0.,0.,1.)):1., s1=uShRange.w>uShRange.z?boltShadow(1,vec3(p,.01),vec3(0.,0.,1.)):1.;
    vec3 bd=boltDiffuseRange(P,n,.3,uShRange.x,uShRange.y)*s0+boltDiffuseRange(P,n,.3,uShRange.z,uShRange.w)*s1+restDiffuse(P,n,.3);
    vec3 body=bed*att+uScat*(1.-att)*(ambient(n)*mix(.3,1.,open)+bd*uBoltGain*.55+lampLight(P,n,.5)*.6);
    if(uCharge>.001){
        float rr=length(p);
        float piezo=(exp(-42.*abs(rr-1.38))+.78*exp(-38.*abs(rr-2.45)))*smoothstep(3.55,2.75,rr);
        float rwave=.62+.38*sin(atan(p.y,p.x)*6.-time*3.4);
        float centerGlow=exp(-rr*.72)*.26*smoothstep(3.55,1.6,rr);
        body+=vec3(.28,.19,.86)*(piezo*rwave+centerGlow)*uCharge*(1.-.50*F);
    }
    vec3 bsp=boltSpec(P,n,V,.42)*uBoltGain*.14; bsp/=1.+3.5*max(max(bsp.r,bsp.g),bsp.b); vec3 sp=bsp+lampSpec(P,n,V,.16)*.85+uMoonCol*ggx(n,V,uMoonDir,.14)*moonShadow(P,n);
    float steep=sat(length(g)*.85-.36), crown=smoothstep(.05,.15,H0);
    float foam=sat(steep*.95+crown*.75)*smoothstep(.28,.76,nz2(p*38.+time*3.)+.45*nz2(p*9.)+steep*.32);
    vec3 c=mix(body,refl,F)+sp*min(1.,F*6.+.25);
    vec3 foamCol=(ambient(n)*1.4+bd*uBoltGain*.92+uMoonCol*.52+lampLight(P,n,.6))*vec3(.75,.73,.94);
    c=mix(c,foamCol,foam*.68);
    vec4 f=fogAt(P); o=vec4(mix(c,f.rgb,f.a),0.);
}
""",
    "bolt.vert": """#version 330
uniform mat4 VP; uniform vec3 eye; uniform float uPxK,uMinPx,uWide;
layout(location=0) in vec3 aP; layout(location=1) in vec3 aD; layout(location=2) in vec3 aW; layout(location=3) in vec3 aC;
out vec3 c; out float s,a; out vec3 P;
void main(){ vec3 e=eye-aP; float r=length(e); vec3 n=cross(aD,e/r); float l=length(n); n=l>1e-5?n/l:vec3(0.,0.,1.); float w=aW.y*.5*uWide, m=uMinPx*uPxK*r; float k=min(1.,w/m); w=max(w,m); P=aP+n*aW.x*w; s=aW.x; a=aW.z*mix(1.,k,.8); c=aC; gl_Position=VP*vec4(P,1.); }
""",
    "bolt.frag": """#version 330
in vec3 c,P; in float s,a; out vec4 o; uniform int uMirror,uMode; uniform float uCore; uniform int uManual; uniform sampler2D uDep; uniform vec2 uPix;
void main(){ if(uMirror==1&&P.z<0.)discard; if(uManual==1&&gl_FragCoord.z>texture(uDep,gl_FragCoord.xy*uPix).r+2e-6)discard; float x=abs(s); vec3 v; if(uMode==0){ float k=exp(-x*x*3.5); v=mix(c*1.1,vec3(1.),.72*k)*k*uCore; } else { float k=exp(-x*x*4.5)*(1.-x); v=c*c*k; } o=vec4(v*a,0.); }
""",
    "sprite.vert": """#version 330
#include <common>
#include <bolt>
uniform mat4 VP; uniform vec3 rt,up; uniform float uBoltGain,uPxK;
layout(location=0) in vec2 aQ; layout(location=1) in vec4 iP; layout(location=2) in vec4 iV; layout(location=3) in vec4 iC; layout(location=4) in vec4 iK;
out vec2 q; out vec4 c; flat out vec4 k; out vec3 P;
void main(){ vec3 ce=iP.xyz; float s=max(iP.w,.55*uPxK*distance(eye,ce)), thin=min(1.,iP.w/s); vec3 e=normalize(eye-ce); vec3 ax=rt*cos(iV.w)+up*sin(iV.w),ay=cross(e,ax); float L=length(iV.xyz); if(L>1e-5){ vec3 d=iV.xyz-e*dot(iV.xyz,e); float l=length(d); if(l>1e-5){ay=d/l;ax=cross(ay,e)*(iK.x==1.?.55:1.);} P=ce+ax*aQ.x*s+ay*aQ.y*(s+l*.5); } else P=ce+ax*aQ.x*s+ay*aQ.y*s;
    q=aQ; k=iK; vec3 col=iC.rgb; if(iK.y>0.){ vec3 l=ambient(vec3(0.,0.,1.))*.9+uMoonCol*.55+boltDiffuse(ce,e,1.)*uBoltGain+lampLight(ce,e,1.); col*=mix(vec3(1.),l,iK.y); } float di=distance(eye,ce)/max(iP.w,1e-5); thin*=iK.x==4.?smoothstep(22.,48.,di):iK.x==2.?smoothstep(1.2,3.5,di):1.;
    vec4 f=fogAt(ce); c=vec4(iK.x==0.?col*(1.-f.a):mix(col,f.rgb,f.a),iC.a*thin); gl_Position=VP*vec4(P,1.); }
""",
    "sprite.frag": """#version 330
in vec2 q; in vec4 c; flat in vec4 k; in vec3 P; out vec4 o; uniform int uMirror; uniform sampler2D uDep; uniform vec2 uPix; uniform float uNear,uFar; uniform int uSoft;
float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);} float ns(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
float zl(float z){return 2.*uNear*uFar/(uFar+uNear-(2.*z-1.)*(uFar-uNear));}
void main(){ if(uMirror==1&&P.z<0.)discard; float r=length(q); int t=int(k.x+.5); float a=0.; vec3 col=c.rgb;
    if(t==0){ a=exp(-r*r*5.)*(1.-smoothstep(.8,1.,r)); o=vec4(col*a*c.a,0.); return; }
    if(t==1){ a=smoothstep(1.,.75,r); float z=sqrt(max(0.,1.-r*r)); col=col*(.30+.9*pow(1.-z,1.6))+vec3(1.,.98,1.05)*max(max(col.r,col.g),col.b)*pow(max(0.,1.-length(q-vec2(-.3,.38))*2.1),2.)*2.2; a*=.55+.45*(1.-z); }
    else if(t==2){ float n=ns(q*2.1+k.z*40.)*.6+ns(q*4.7+k.z*90.)*.4; a=pow(max(0.,1.-r),1.3)*smoothstep(.18,.75,n+.25*(1.-r)); }
    else if(t==3){ float an=atan(q.x,q.y); float e=.42+.50*pow(abs(cos(an*3.5*.5)),2.2)*(.55+.45*cos(an*.5)); a=smoothstep(e,e-.06,r); col*=.75+.5*ns(q*6.+k.z*9.); }
    else if(t==4){ float n=.80+.20*ns(vec2(atan(q.y,q.x)*1.8+k.z*20.,k.z*7.)); a=smoothstep(n,n-.08,r); vec3 m=vec3(q/n,sqrt(max(0.,1.-r*r/(n*n)))); col*=(.30+.85*max(0.,dot(m,normalize(vec3(-.4,.75,.5)))))*(.7+.6*ns(q*5.+k.z*50.)); }
    a*=c.a; if(uSoft==1&&t==2){ float z=zl(texture(uDep,gl_FragCoord.xy*uPix).r)-zl(gl_FragCoord.z); a*=clamp(z/.45,0.,1.); } if(a<.003)discard; o=vec4(col*a,t==1?a*.30:a); }
""",
    "figure.vert": """#version 330
#include <common>
uniform mat4 VP; uniform float dt,uHull; uniform int uLight; uniform mat3 uHead; uniform vec3 uPush;
layout(location=0) in vec3 P0; layout(location=1) in vec3 N0; layout(location=2) in vec3 P1; layout(location=3) in vec2 aT; layout(location=4) in vec3 aC; layout(location=5) in vec4 aA; layout(location=6) in vec2 aS;
out vec3 P,N,C; out vec2 T,S; out vec4 A;
void main(){ vec3 p=mix(P0,P1,dt); N=N0; P=p; T=aT; C=aC; A=aA; S=aS;
    if(uLight==1){vec3 m=normalize(N0+vec3(0.,0.,1e-6));S=vec2(figureOpen(p,m),keyOpen(p,m));}
    vec3 q=p+uPush; if(uHull>0.)q+=normalize(N0+vec3(0.,0.,1e-6))*uHull*aA.x; gl_Position=VP*vec4(q,1.); }
""",
    "figure.frag": """in vec3 P,N,C; in vec2 T,S; in vec4 A; out vec4 o;
uniform sampler2D tex,gloss; uniform int kind,hasGloss,uMirror,dark; uniform vec3 shade,ink,rt,up,fwd,uKey; uniform mat3 uHead;
uniform vec3 hmul,hadd,litc,shac,rimc,uSkinShadow,uSkinAoTint,uHairShadow,uHairLit,uHairHi,uClothShadow,uInkTint,uInkLift,uOverTint;
uniform float uHull,uBase,uBoltGain,uBoltFace,uRim,alpha,inkk,uKage,uFlashEdge,uSkinKnee;
uniform vec4 uLid[12],uBox,uWhite,uDisc,uIris,uPupil,uEyeLamp,uHi,uTile[4]; uniform vec2 uEnds; uniform vec3 uBaseC,uRound,uFoot;
float lidRow(float a){ float k=clamp((a-uEnds.x)/(uEnds.y-uEnds.x),0.,1.)*47.,f=floor(min(k,46.)); int i=int(f),j=i+1; return mix(uLid[i>>2][i&3],uLid[j>>2][j&3],k-f); }
vec3 tile(int i,vec2 q){ return textureLod(tex,uTile[i].xy+clamp(q,.002,.998)*uTile[i].zw,0.).rgb; }
vec3 eyeball(vec2 t,float flash){
  vec2 p=uBox.xy+t*uBox.zw,w2=fwidth(p); float w=max(max(w2.x,w2.y),.05),d=p.y-lidRow(p.x);
  vec3 c=tile(0,vec2((p.x-uWhite.x)/(uWhite.y-uWhite.x),(d-uWhite.z)/(uWhite.w-uWhite.z)));
  vec2 q=(p-uIris.xy)/uIris.zw,u=q-uPupil.xy,e=u/uPupil.zw; float r=length(e);
  vec2 k=mix(1./uHi.zw,vec2(1.),smoothstep(0.,4.6,r)),h=uPupil.xy+u*k,half2=uDisc.xy*2.; vec3 i=tile(2,h/half2+.5);
  vec2 g=uEyeLamp.xy+(p-uIris.xy-uEyeLamp.xy-uHi.xy)/uEyeLamp.zw,b=g/half2+.5; if(all(lessThan(abs(b-.5),vec2(.5))))i=clamp(i+max(tile(1,b)-tile(2,b),0.),0.,1.);
  float th=3.7*(1.-.35*smoothstep(.55,1.,abs(p.x-58.)/28.)),s=max(w*.6,.25),k1=1.-smoothstep(th-s,th+s,d),k2=1.-smoothstep(0.,5.,d-th);
  i*=mix(vec3(1.),uSkinShadow,k1*.95); i*=mix(vec3(1.),mix(vec3(1.),uSkinShadow,.55),.40*k2*(1.-k1)); i*=1.+.20*flash*smoothstep(-2.,9.,d);
  vec2 oo=(p-uIris.xy-uEyeLamp.xy-uHi.xy)/(uDisc.zw*uEyeLamp.zw); float z=(length(oo)-1.)*min(uDisc.z*uEyeLamp.z,uDisc.w*uEyeLamp.w),a=max(w*.5,.17); i=mix(i,vec3(1.),1.-smoothstep(.025-a,.025+a,z));
  float sd=(tile(3,q/half2+.5).r-.5)*8.*min(uIris.z,uIris.w); return mix(c,i,clamp(sd/max(w,.076)+.5,0.,1.)*step(abs(q.x),uDisc.x)*step(abs(q.y),uDisc.y));
}
vec3 lin(vec3 c){return pow(max(c,0.),vec3(2.2));}
vec3 softSkinKnee(vec3 x,float knee){ if(knee<=0.)return x; float m=max(max(x.r,x.g),x.b); return m<=knee*.65?x:x*((knee*.65+(knee*.35)*(1.-exp(-(m-knee*.65)/max(knee*.35,1e-3))))/max(m,1e-5)); }
void main(){
    if(uMirror==1&&P.z<0.)discard;
    if(uHull>0.){ if(kind==1&&A.y>.5)discard; vec3 l=ink*uInkTint+uInkLift; vec3 c=lin(l)*(uBase+.35*dot(boltDiffuse(P,normalize(N),1.),vec3(.33))*uBoltGain); vec4 f=fogAt(P); c*=uBaseC; o=vec4(mix(c,f.rgb,f.a),1.); return; }
    vec3 n=normalize(N),v=normalize(eye-P); if(!gl_FrontFacing&&kind!=9&&kind!=3&&uMirror==0)n=-n; if(dot(n,v)<0.&&(kind==1||kind==2||kind==6))n=-n;
    vec2 cap=vec2(dot(n,rt),-dot(n,up))*.49+.5; vec3 c=texture(tex,T,-.4).rgb; if(kind==5)c=texture(tex,cap).rgb; if(hasGloss==1)c=1.-(1.-c)*(1.-.66*texture(gloss,cap).rgb);
    float ao=S.x; if(kind!=1)ao=mix(.25,1.,ao); float nv=sat(dot(n,v)),f=1.-nv; float ms=S.y;
    float s0=1.,s1=1.; if(uMirror==0){ s0=uShRange.y>uShRange.x?boltShadow(0,P,n):1.; s1=uShRange.w>uShRange.z?boltShadow(1,P,n):1.; }
    float soft=kind==1?.62:kind==0?.22:.10; s0=mix(s0,1.,soft); s1=mix(s1,1.,soft);
    float wrap=kind==1?.75:kind==0?.30:kind==2?.55:.22; vec3 nb=n;
    vec3 b,alb; float sp=0.,ro=.5; vec3 extra=vec3(0.);
    if(kind==9){ b=eyeball(T,uFlashEdge)*litc; alb=b; nb=-fwd; wrap=.9; }
    else if(kind==3||kind==10){ b=c*litc; alb=b; nb=-fwd; wrap=.9; if(kind==10){ float q=smoothstep(.30,.62,abs(dot(n,fwd)))*A.y*alpha; b=mix(c*litc,uOverTint,inkk); vec3 l=lin(b)*(uBase*uBaseC+uBoltFace*dot(boltDiffuse(P,-fwd,.9),vec3(.33))); o=vec4(l*q,q); return; } }
    else if(kind==1){
        vec3 m=normalize(uHead*C); float top=A.y,key=S.y; float form=smoothstep(-.24,.62,dot(normalize(m+up*.10),uKey));
        float lit=form*mix(1.,key,.34+.40*top)*mix(.62,1.,smoothstep(.08,.85,ao)); float s=sat((1.-lit)*uKage);
        b=c*mix(litc,shac,s); b=mix(b,b*vec3(1.045,.955,.985),3.2*s*(1.-s)*.55); alb=c*mix(vec3(1.),vec3(.94,.88,.95),s); nb=normalize(mix(n,m,.75)); ro=.45; sp=.05;
    }
    else if(kind==0){
        float nd=dot(n,uKey),band=smoothstep(-.18,.42,nd)*mix(.30,1.,ms); band=mix(band,sat(.52+nd*.55),.25)*mix(.55,1.,smoothstep(.15,.9,ao));
        b=c*mix(uSkinShadow,vec3(1.,.955,1.005),band); alb=c; ro=.42; sp=.06;
    }
    else if(kind==2){
        vec3 dx=dFdx(P),dy=dFdy(P); vec2 tx=dFdx(T),ty=dFdy(T); vec3 t=dx*ty.x-dy*tx.x; t=length(t)>1e-12?normalize(t):up;
        float nd=dot(n,uKey),band=smoothstep(.02,.35,nd)*mix(.35,1.,ms)*mix(.4,1.,ao); if(dark==1)band*=.5;
        b=(c*hmul+hadd*(.55+.45*ao)*sat(.35+.65*dot(n,normalize(up+.4*rt))))*mix(uHairShadow,uHairLit,band);
        float bl=pow(sat(1.-abs(dot(n,up)-.476)),15.)*sat(nv+.21); b+=uHairHi*bl*(.45+.55*ao)*(.6+dot(c,vec3(.55))); alb=c*hmul*.9+hadd*.8; ro=.34; sp=.10;
        nb=normalize(n-t*dot(n,t)*.6); extra=rimc*pow(sat(1.-pow(dot(t,normalize(uMoonDir+v)),2.)),40.)*.10*ao*sat(.3+dot(n,uMoonDir));
    }
    else if(kind==4){ float br=smoothstep(.22,.88,max(c.r,.8*c.b)); b=c*(.72+.30*smoothstep(-.4,.9,dot(n,uKey)))+uHairHi*2.4*br*.45; alb=c; ro=.22; sp=.25; }
    else if(kind==5){ b=c*vec3(1.02,.96,1.06)*mix(.55,1.,ao); alb=c; ro=.24; sp=.9; }
    else if(kind==11){ b=c*.55; alb=c*.6; }
    else { float nd=dot(n,uKey),tr=smoothstep(.065,.25,nd)*mix(.20,1.,ms)*mix(.35,1.,smoothstep(.15,.8,ao)); vec3 sh=mix(uClothShadow,sqrt(shade)*vec3(.86,.86,.96),.58); b=c*mix(sh,vec3(1.,.96,1.01),tr)*mix(.72,1.,ao); alb=c; ro=kind==8?.28:.46; sp=kind==8?.16:.07; }
    vec3 L=lin(b)*uBase*uBaseC*mix(uFoot.z,1.,smoothstep(uFoot.x,uFoot.y,P.z));
    vec3 al=lin(alb); float gain=(kind==1||kind==3||kind==9)?uBoltFace:uBoltGain;
    vec3 bd=boltDiffuseRange(P,nb,wrap,uShRange.x,uShRange.y)*s0+boltDiffuseRange(P,nb,wrap,uShRange.z,uShRange.w)*s1+restDiffuse(P,nb,wrap); L+=al*bd*gain*mix(kind==0?.40:.55,1.,ao); if(kind==0)L*=mix(uSkinAoTint,vec3(1.),smoothstep(.10,.72,ao));
    L+=al*lampLight(P,nb,wrap)*mix(.5,1.,ao)+al*uRound*mix(.45,1.,ao)*(.72+.28*dot(nb,-fwd));
    if(kind==0||kind==1)L=softSkinKnee(L,uSkinKnee);
    if(uMirror==0&&sp>0.){ vec3 bs=boltSpecRange(P,n,v,ro,uShRange.x,uShRange.y)*s0+boltSpecRange(P,n,v,ro,uShRange.z,uShRange.w)*s1+restSpec(P,n,v,ro); L+=bs*gain*sp*mix(vec3(1.),al*2.5,kind==5?1.:0.)*ao; }
    L+=extra*extra;
    if(kind!=3&&kind!=9&&uMirror==0){
        vec3 bk=boltDiffuse(P,normalize(n*.55-v*.85),.25); float r=pow(f,kind==1?3.2:2.4)*smoothstep(.25,.9,ao+.15); L+=bk*r*uRim*mix(rimc,vec3(1.),.35)*(kind==1?.45:1.); L+=lin(rimc)*pow(f,3.)*smoothstep(-.1,.7,dot(n,up*.5+rt*.4))*.10*(kind==1?.5:1.)*ao; }
    vec4 fg=fogAt(P); o=vec4(mix(L,fg.rgb,fg.a),1.);
}
""",
    "air.frag": """#version 330
#include <common>
#include <bolt>
in vec2 uv; out vec4 o; uniform sampler2D uDep; uniform mat3 uCam; uniform vec2 uFov; uniform float uNear,uFar,uAir; uniform vec3 uAirC; uniform int uColN; uniform vec4 uCol[6],uColK[6];
vec3 column(int i,vec3 e,vec3 d,float t,float soft){
    vec2 a=e.xy-uCol[i].xy; float A=dot(d.xy,d.xy),B=dot(a,d.xy),t0=-B/max(A,1e-6),R=uColK[i].x*soft; if(t0<0.||t0>t+R)return vec3(0.); vec2 m=a+d.xy*t0; float hz=e.z+d.z*t0-uCol[i].z; if(hz<-.35||hz>uCol[i].w)return vec3(0.);
    float side=dot(m,vec2(-d.y,d.x)/sqrt(max(A,1e-6)))/R, s=uColK[i].z*9.; float st=nz2(vec2(side*7.+s,hz*.35-time*16.))*.6+nz2(vec2(side*19.,hz*.8-time*30.))*.4, flare=1.+1.1*exp(-max(hz,0.)*2.6); side/=flare;
    return (vec3(.46,.30,1.)*exp(-side*side*2.2)*(.35+1.1*st)+vec3(1.,.93,1.)*exp(-side*side*16.)*(.6+.8*st)*1.6)*uColK[i].y*smoothstep(-.35,.05,hz)*mix(1.,.35,hz/uCol[i].w)*smoothstep(0.,.6,t-t0+R); }
void main(){ float z=texture(uDep,uv).r; vec3 d=uCam*vec3((uv*2.-1.)*uFov,1.); float l=length(d); d/=l; float zl=2.*uNear*uFar/(uFar+uNear-(2.*z-1.)*(uFar-uNear)); float t=min(zl*l,70.); vec3 c=boltAir(eye,d,t)*uAir*uAirC;
    if(uColN>0){ vec3 P=eye+d*t; float w=smoothstep(.06,.02,abs(P.z))*step(t,69.); vec3 r=normalize(vec3(d.xy,-d.z)+vec3(nz2(P.xy*9.+time)-.5,nz2(P.xy*9.+7.-time)-.5,0.)*.16); float F=.06+.94*pow(1.-clamp(-d.z,0.,1.),5.);
        for(int i=0;i<uColN;i++){ c+=column(i,eye,d,t,1.); if(w>0.)c+=column(i,P,r,60.,1.35)*w*min(.75,F+.10); } }
    o=vec4(c,1.); }
""",
    "airadd.frag": """#version 330
in vec2 uv; out vec4 o; uniform sampler2D a,uDep; uniform float uNear,uFar; uniform vec2 uLow;
float zl(float z){return 2.*uNear*uFar/(uFar+uNear-(2.*z-1.)*(uFar-uNear));}
void main(){ float z=zl(texture(uDep,uv).r); vec2 q=uv*uLow-.5,f=fract(q),b=floor(q); vec3 s=vec3(0.); float w=0.; for(int y=-1;y<=2;y++)for(int x=-1;x<=2;x++){ vec2 u=(b+vec2(x,y)+.5)/uLow; vec2 d=abs(vec2(x,y)-f); float k=max(0.,1.-d.x*.5)*max(0.,1.-d.y*.5); float zi=zl(texture(uDep,u).r); k*=1./(.0005+pow(abs(z-zi)/z,2.)*40.+.002); s+=texture(a,u).rgb*k; w+=k; } o=vec4(min(s/max(w,1e-6),vec3(60.)),0.); }
""",
    "dof.frag": """#version 330
in vec2 uv; out vec4 o; uniform sampler2D a,b,uDep; uniform float uNear,uFar,uFocus,uApe,uMax; uniform vec2 uAsp;
float zl(float z){return 2.*uNear*uFar/(uFar+uNear-(2.*z-1.)*(uFar-uNear));} float coc(float z){return clamp(uApe*(z-uFocus)/z,-uMax*.6,uMax);}
void main(){
    float z=zl(texture(uDep,uv).r),c0=coc(z); vec4 q0=texture(a,uv); if(uApe<=0.){o=q0;return;}
    float hy=float(textureSize(b,0).y),px=1./hy,ac0=abs(c0);
    float ph=6.2832*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    float baseLod=clamp(log2(max(1.,ac0*hy*.20)),0.,3.8);
    float big=smoothstep(px*.8,px*3.,ac0);
    vec3 s=mix(q0.rgb,textureLod(b,uv,baseLod).rgb,big); float w=mix(1.,.35,big); s*=w;
    for(int i=0;i<14;i++){
        float R=i<5?1.0:2.1,t=i<5?float(i)*1.25664+.3:float(i-5)*.698132,r=R*px;
        vec2 u=clamp(uv+vec2(cos(t),sin(t))*r*uAsp,vec2(.001),vec2(.999));
        float zi=zl(texture(uDep,u).r),ci=coc(zi);
        float cov=zi>z+.02?min(abs(ci),ac0*1.2):abs(ci);
        float k=smoothstep(r-.55*px,r+.55*px,cov)*(i<5?.11:.145);
        s+=texture(a,u).rgb*k; w+=k;
    }
    for(int i=2;i<72;i++){
        float r=sqrt((float(i)+.5)/72.),t=float(i)*2.399963+ph*.28;
        vec2 u=clamp(uv+vec2(cos(t),sin(t))*r*uMax*uAsp,vec2(.001),vec2(.999));
        float zi=zl(texture(uDep,u).r),ci=coc(zi);
        float cov=zi>z+.02?min(abs(ci),ac0*1.18):abs(ci);
        float k=smoothstep(r*uMax-.0009,r*uMax+.0009,cov);
        float tapLod=clamp(log2(max(1.,cov*hy*.24)),0.,4.2);
        vec3 x=mix(texture(a,u).rgb,textureLod(b,u,tapLod).rgb,smoothstep(px,px*3.2,cov));
        k*=1.+.52*smoothstep(.35,2.2,dot(x,vec3(.2126,.7152,.0722)));
        s+=x*k; w+=k;
    }
    o=vec4(s/max(w,1e-4),q0.a);
}
""",
    "dof2.frag": """#version 330
in vec2 uv; out vec4 o; uniform sampler2D a,uDep; uniform float uNear,uFar,uFocus,uApe,uMax;
float zl(float z){return 2.*uNear*uFar/(uFar+uNear-(2.*z-1.)*(uFar-uNear));} float coc(float z){return clamp(uApe*(z-uFocus)/z,-uMax*.6,uMax);}
void main(){ vec4 q0=texture(a,uv); vec2 px=1./vec2(textureSize(a,0)); float c0=uApe<=0.?0.:abs(coc(zl(texture(uDep,uv).r))), k=smoothstep(px.y*1.2,px.y*2.6,c0); if(k<=0.){o=q0;return;}
    vec3 s=q0.rgb; float w=1.; for(int y=-1;y<2;y++)for(int x=-1;x<2;x++){ if(x==0&&y==0)continue; vec2 u=uv+vec2(x,y)*px; float g=smoothstep(px.y*.9,px.y*2.,abs(coc(zl(texture(uDep,u).r)))); s+=texture(a,u).rgb*g; w+=g; } o=vec4(mix(q0.rgb,s/w,k),q0.a); }
""",
    "grade.frag": """#version 330
in vec2 uv; out vec4 o; uniform sampler2D a,g; uniform float uFade,uExp,uBloom,uFlash,uSatu,uVig,uGrain,uSeed,uCon; uniform vec3 uLift,uGain,uFlashC,uTint; uniform float uTintK; uniform vec2 uAsp;
float h(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233))+uSeed*1.37)*43758.5453);}
vec3 sh(vec3 x){ float k=.58; vec3 y=k+(1.-k)*(1.-exp(-(x-k)/(1.-k)*.82)); return mix(x,y,step(k,x)); }
void main(){ vec2 d=(uv-.5)*vec2(1.,uAsp.y); float r=length(d); vec4 q0=texture(a,uv); vec3 c=max(q0.rgb,0.); vec2 ca=(uv-.5)*r*r*.0035; c.r=texture(a,uv+ca).r; c.b=texture(a,uv-ca).b; c+=texture(g,uv).rgb*uBloom*(1.-.45*q0.a); c*=uExp*(1.+2.8*uFlash); c=c*uGain+uLift*.01; c+=uFlashC*uFlash*.02; c*=1.-uFade;
    float m=max(max(c.r,c.g),c.b); vec3 t=sh(c); vec3 t2=c*(sh(vec3(m)).r/max(m,1e-5)); c=mix(t,t2,.55); c=pow(max(c,0.),vec3(1./2.2)); { float l=dot(c,vec3(.30,.55,.15)), warm=clamp((c.r-c.b)*4.,0.,1.); c=mix(c,l*uTint,uTintK*(1.-.86*q0.a)*(1.-smoothstep(.12,.80,l))*(1.-warm)); } c=mix(vec3(dot(c,vec3(.25,.6,.15))),c,uSatu); c=clamp(c,0.,1.); c=mix(c,c*c*(3.-2.*c),uCon); c*=1.-uVig*smoothstep(.25,.85,r); c+=(h(gl_FragCoord.xy)-.5)*uGrain*(1.-.6*dot(c,vec3(.33)))+(h(gl_FragCoord.yx+3.1)-.5)/255.; o=vec4(c,1.); }
""",
}


def assemble_shader(name: str, includes: tuple[str, ...] = ()) -> str:
    """Assemble GLSL 3.30 shader source `name` by expanding `#include <key>` directives."""
    if name not in SHADER_SOURCES:
        raise KeyError(f"unknown storm shader: {name}")
    src = SHADER_SOURCES[name]
    if not src.lstrip().startswith("#version"):
        src = "#version 330\n" + "".join(f"#include <{inc}>\n" for inc in includes) + src
    for _ in range(3):
        src = re.sub(
            r"^#include <(\w+)>\s*$",
            lambda match: re.sub(r"^\s*#version.*$", "", SHADER_INCLUDES[match.group(1)], flags=re.M),
            src,
            flags=re.M,
        )
    return src
