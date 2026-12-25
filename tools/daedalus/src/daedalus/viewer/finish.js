// The sums behind look.finish: where the lights stand, what their shadow maps cover, and how a standing picture is moved.
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>{const n=Math.hypot(...a);return a.map(v=>v/n)};

// A light that goes around with the camera. angle: how far the camera has gone around from the front
function around(v,angle){
  const c=Math.cos(angle),s=Math.sin(angle);
  return [c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]];
}

// The box of all points that a bone carries, bone by bone: six numbers, the middle and half the size. NaN: no points
function boxes(points,joints,shares,bones){
  const low=new Float32Array(3*bones).fill(Infinity),high=new Float32Array(3*bones).fill(-Infinity);
  for(let v=0;v<points.length/3;v++)for(let k=0;k<4;k++){
    if(!shares[4*v+k])continue;
    const b=3*joints[4*v+k];
    for(let c=0;c<3;c++){
      const p=points[3*v+c];
      if(p<low[b+c])low[b+c]=p;
      if(p>high[b+c])high[b+c]=p;
    }
  }
  const out=new Float32Array(6*bones);
  for(let b=0;b<bones;b++)for(let c=0;c<3;c++){
    out[6*b+c]=(low[3*b+c]+high[3*b+c])/2;out[6*b+3+c]=(high[3*b+c]-low[3*b+c])/2;
  }
  return out;
}

// How far the moved body reaches along a direction. A point is a mean of what its bones make of it, so it lies between
function reach(boxes,matrices,axis){
  let low=Infinity,high=-Infinity;
  for(let b=0;b<boxes.length/6;b++){
    const m=16*b,q=6*b;
    if(!(boxes[q+3]>=0))continue;
    let middle=axis[0]*matrices[m+12]+axis[1]*matrices[m+13]+axis[2]*matrices[m+14],half=0;
    for(let c=0;c<3;c++){
      const along=axis[0]*matrices[m+4*c]+axis[1]*matrices[m+4*c+1]+axis[2]*matrices[m+4*c+2];
      middle+=along*boxes[q+c];half+=Math.abs(along)*boxes[q+3+c];
    }
    low=Math.min(low,middle-half);high=Math.max(high,middle+half);
  }
  return [low,high];
}

// Corners of the room that the camera sees, from the nearest to the farthest point of the body
function seen({center,right,up,eye,span,camera},depth){
  const base=dot(center,eye),out=[];
  for(const d of depth)for(const x of [-.5,.5])for(const y of [-.5,.5]){
    const w=camera?Math.max(0,1-(d-base)/camera):1;
    out.push([0,1,2].map(i=>center[i]+right[i]*x*span[0]*w+up[i]*y*span[1]*w+eye[i]*(d-base)));
  }
  return out;
}

// The shadow map of one light covers only the part of the body that the camera sees, so that it is fine there
function lightBox(direction,body,corners,texels,size){
  const flat=Math.hypot(direction[0],direction[1])<1e-6;
  const x=unit(cross(flat?[0,1,0]:[0,0,1],direction)),y=cross(direction,x),away=direction.map(v=>-v);
  const cut=axis=>{
    const [a,b]=body(axis),s=corners.map(p=>dot(p,axis)),low=Math.max(a,Math.min(...s)),high=Math.min(b,Math.max(...s));
    return low<high?[low-.004*size,high+.004*size]:[a,b];
  };
  const X=cut(x),Y=cut(y),Z=body(away).map((v,i)=>v+(i?.01:-.01)*size);
  const wide=[X,Y,Z].map(r=>r[1]-r[0]),texel=Math.max(wide[0],wide[1])/texels,axes=[x,y,away];
  const matrix=[0,1,2].flatMap(i=>[...axes.map((a,k)=>2*a[i]/wide[k]),0]);
  matrix.push(...[X,Y,Z].map((r,k)=>-(r[0]+r[1])/wide[k]),1);
  // The bias grows with the size of a texel: along the surface, and towards the light
  return {matrix,x,y,box:[1/wide[0],1/wide[1],wide[2]],bias:[1.1*texel+.00005*size,.6*texel+.00012*size]};
}

function halton(i,base){let f=1,r=0;while(i){f/=base;r+=f*(i%base);i=Math.floor(i/base)}return r}
// By how many pixels picture n of a standing view is moved, and a turn for the pattern of its soft shadows
function nudge(n){
  if(!n)return [0,0,0];
  const r=.36*Math.sqrt(-2*Math.log(1-.985*halton(n,2))),a=2*Math.PI*halton(n,3);
  return [r*Math.cos(a),r*Math.sin(a),n*.618034%1];
}
// Outlines stay as wide as the spec says for the whole body, and become finer in a close view
const line=share=>Math.min(1,Math.max(.65,share**.22));
